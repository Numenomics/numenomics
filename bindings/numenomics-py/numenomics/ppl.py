"""Numenomics PPL v2 — Thin Python AST-capture builder (`with model(...)` + `export_num()`).

`.num` owns the semantics: this builder constructs pure symbolic expression and
statement trees (zero Python callbacks during density evaluation) and emits
canonical `.num` text via `export_num()` whose lowered `Model` IR hash is
byte-identical to `.num` and R.
"""

from __future__ import annotations

import json
import math
import re
import shutil
import subprocess
import tempfile
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator


def _fmt_num(val: Any) -> str:
    if isinstance(val, Expr):
        return val.render()
    if isinstance(val, DimRef):
        return val.name
    if isinstance(val, bool):
        return "true" if val else "false"
    if isinstance(val, int):
        return str(val)
    if isinstance(val, float):
        if not math.isfinite(val):
            raise ValueError(f"`.num` has no literal for the non-finite value {val!r}")
        if val.is_integer() and abs(val) < 1e15:
            return f"{int(val)}"
        return repr(val)
    raise TypeError(f"unsupported literal in numenomics expression: {val!r}")


# Binding powers of the `.num` parser (`infix_binding_power` in `numenomics-syntax`).
# All binary operators associate to the left except `^`.
_PREC_CMP = 5
_PREC_ADD = 7
_PREC_MUL = 9
_PREC_MATMUL = 11
_PREC_NEG = 13
_PREC_POW = 15
_PREC_ATOM = 100

_BINARY_PREC: dict[str, int] = {
    "==": _PREC_CMP,
    "+": _PREC_ADD,
    "-": _PREC_ADD,
    "*": _PREC_MUL,
    "/": _PREC_MUL,
    "@": _PREC_MATMUL,
    "^": _PREC_POW,
}

_NUMBER_RE = re.compile(r"\d+(\.\d*)?([eE][+-]?\d+)?")


def _text_prec(text: str) -> int:
    """Precedence of raw source text: an atom, or 0 (always parenthesized) if in doubt."""
    if _NUMBER_RE.fullmatch(text):
        return _PREC_ATOM
    depth = 0
    for ch in text:
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
        elif depth == 0 and not (ch.isalnum() or ch in "_."):
            return 0
    return _PREC_ATOM


def literal(val: Any) -> Expr:
    """`val` as an expression: a Python number, a dimension, or an expression itself."""
    if isinstance(val, Expr):
        return val
    text = _fmt_num(val)
    return Expr(text, _PREC_NEG if text.startswith("-") else _PREC_ATOM)


def _operand(val: Any, min_prec: int) -> str:
    """Render `val`, parenthesized when it binds more loosely than `min_prec`."""
    expr = literal(val)
    return expr.text if expr.prec >= min_prec else f"({expr.text})"


def _binary(op: str, lhs: Any, rhs: Any) -> Expr:
    """Render `lhs op rhs` so that the `.num` parser recovers exactly this tree."""
    prec = _BINARY_PREC[op]
    if op == "^":
        # Right-associative, and a unary minus needs no parentheses in the exponent.
        left, right = _operand(lhs, prec + 1), _operand(rhs, _PREC_NEG)
    else:
        left, right = _operand(lhs, prec), _operand(rhs, prec + 1)
    return Expr(f"{left} {op} {right}", prec)


@dataclass(frozen=True)
class DimRef:
    """Symbolic reference to a declared named dimension."""

    name: str
    kind: str = "set"
    parent: str | None = None
    map_var: str | None = None
    static_size: int | None = None

    def format_decl(self) -> str:
        if self.kind == "set":
            base = self.name
        elif self.kind == "seq":
            base = f"seq {self.name}"
        elif self.kind == "nested":
            base = f"{self.name}: nested({self.parent}, {self.map_var})"
        else:
            raise ValueError(f"unknown dim kind {self.kind!r}")
        if self.static_size is not None:
            return f"{base} = {self.static_size}"
        return base


@dataclass(frozen=True)
class TypeSpec:
    """Symbolic `.num` type/support annotation (e.g. `Real[Obs]`, `Positive`, `Index(School)[Obs]`)."""

    support: str
    dims: tuple[str, ...] = ()

    def __getitem__(self, item: DimRef | str | tuple[DimRef | str, ...]) -> TypeSpec:
        items = item if isinstance(item, tuple) else (item,)
        names = tuple(d.name if isinstance(d, DimRef) else str(d) for d in items)
        return TypeSpec(self.support, self.dims + names)

    def render(self) -> str:
        if self.dims:
            return f"{self.support}[{', '.join(self.dims)}]"
        return self.support


Real = TypeSpec("real")
Positive = TypeSpec("positive")
Unit = TypeSpec("unit")
Int = TypeSpec("int")
Bool = TypeSpec("bool")


def Lower(bound: Any) -> TypeSpec:
    return TypeSpec(f"lower({_fmt_num(bound)})")


def Upper(bound: Any) -> TypeSpec:
    return TypeSpec(f"upper({_fmt_num(bound)})")


def Interval(lo: Any, hi: Any) -> TypeSpec:
    return TypeSpec(f"interval({_fmt_num(lo)}, {_fmt_num(hi)})")


def Index(dim: DimRef | str) -> TypeSpec:
    d = dim.name if isinstance(dim, DimRef) else str(dim)
    return TypeSpec(f"index[{d}]")


def Simplex(dim: DimRef | str) -> TypeSpec:
    d = dim.name if isinstance(dim, DimRef) else str(dim)
    return TypeSpec(f"simplex[{d}]")


def Ordered(dim: DimRef | str) -> TypeSpec:
    d = dim.name if isinstance(dim, DimRef) else str(dim)
    return TypeSpec(f"ordered[{d}]")


def Finite(dim: DimRef | str) -> TypeSpec:
    d = dim.name if isinstance(dim, DimRef) else str(dim)
    return TypeSpec(f"finite[{d}]")


def CholCorr(dim: DimRef | str) -> TypeSpec:
    d = dim.name if isinstance(dim, DimRef) else str(dim)
    return TypeSpec(f"chol_corr[{d}]")


@dataclass(frozen=True)
class Expr:
    """Pure symbolic expression node lowering directly to `.num`.

    `prec` is the binding power of the outermost operator in `text`. Operators use
    it to add the parentheses the expression tree needs. Without it, `text` is
    treated as an atom only if it visibly is one.
    """

    text: str
    prec: int = field(default=-1, compare=False, repr=False)

    def __post_init__(self) -> None:
        if self.prec < 0:
            object.__setattr__(self, "prec", _text_prec(self.text))

    def render(self) -> str:
        return self.text

    def __getitem__(self, item: Any) -> Expr:
        items = item if isinstance(item, tuple) else (item,)
        idxs = ", ".join(_fmt_num(x) for x in items)
        return Expr(f"{_operand(self, _PREC_ATOM)}[{idxs}]", _PREC_ATOM)

    def __neg__(self) -> Expr:
        return Expr(f"-{_operand(self, _PREC_NEG + 1)}", _PREC_NEG)

    def __add__(self, other: Any) -> Expr:
        return _binary("+", self, other)

    def __radd__(self, other: Any) -> Expr:
        return _binary("+", other, self)

    def __sub__(self, other: Any) -> Expr:
        return _binary("-", self, other)

    def __rsub__(self, other: Any) -> Expr:
        return _binary("-", other, self)

    def __mul__(self, other: Any) -> Expr:
        return _binary("*", self, other)

    def __rmul__(self, other: Any) -> Expr:
        return _binary("*", other, self)

    def __truediv__(self, other: Any) -> Expr:
        return _binary("/", self, other)

    def __rtruediv__(self, other: Any) -> Expr:
        return _binary("/", other, self)

    def __pow__(self, other: Any) -> Expr:
        return _binary("^", self, other)

    def __rpow__(self, other: Any) -> Expr:
        return _binary("^", other, self)

    def __matmul__(self, other: Any) -> Expr:
        return _binary("@", self, other)

    def eq(self, other: Any) -> Expr:
        return _binary("==", self, other)


@dataclass(frozen=True)
class Dist:
    """Symbolic probability distribution call."""

    name: str
    args: tuple[Any, ...]
    modifier: str | None = None

    def trunc(self, lo: Any = None, hi: Any = None) -> Dist:
        """Returns a copy of this distribution truncated to `[lo, hi]` (`None` renders as `_`)."""
        lo_str = "_" if lo is None else _fmt_num(lo)
        hi_str = "_" if hi is None else _fmt_num(hi)
        return self._with_modifier(f"trunc({lo_str}, {hi_str})")

    def weight(self, w: Any) -> Dist:
        """Returns a copy of this distribution weighted by `w` (`| weight(w)`)."""
        return self._with_modifier(f"weight({_fmt_num(w)})")

    def _with_modifier(self, modifier: str) -> Dist:
        if self.modifier is not None:
            raise ValueError(
                f"`.num` allows one modifier per distribution: cannot add `{modifier}` "
                f"to `{self.render()}`"
            )
        return Dist(self.name, self.args, modifier=modifier)

    def render(self) -> str:
        rendered = ", ".join(_fmt_num(a) for a in self.args)
        base = f"{self.name}({rendered})"
        if self.modifier is not None:
            return f"{base} | {self.modifier}"
        return base


def Normal(mu: Any, sigma: Any) -> Dist:
    return Dist("normal", (mu, sigma))


def HalfNormal(sigma: Any) -> Dist:
    return Dist("half_normal", (sigma,))


def StudentT(nu: Any, mu: Any, sigma: Any) -> Dist:
    return Dist("student_t", (nu, mu, sigma))


def HalfCauchy(scale: Any) -> Dist:
    return Dist("half_cauchy", (scale,))


def Exponential(rate: Any) -> Dist:
    return Dist("exponential", (rate,))


def Gamma(alpha: Any, beta: Any) -> Dist:
    return Dist("gamma", (alpha, beta))


def Beta(alpha: Any, beta: Any) -> Dist:
    return Dist("beta", (alpha, beta))


def Uniform(lo: Any, hi: Any) -> Dist:
    return Dist("uniform", (lo, hi))


def Pareto(m: Any, alpha: Any) -> Dist:
    return Dist("pareto", (m, alpha))


def BernoulliLogit(eta: Any) -> Dist:
    return Dist("bernoulli_logit", (eta,))


def PoissonLog(eta: Any) -> Dist:
    return Dist("poisson_log", (eta,))


def NegBinomial2Log(eta: Any, phi: Any) -> Dist:
    return Dist("neg_binomial_2_log", (eta, phi))


def Categorical(probs: Any) -> Dist:
    return Dist("categorical", (probs,))


def Dirichlet(alpha: Any) -> Dist:
    return Dist("dirichlet", (alpha,))


def MvNormal(mu: Any, cov: Any) -> Dist:
    return Dist("mv_normal", (mu, cov))


def MvNormalChol(mu: Any, l_cov: Any) -> Dist:
    return Dist("mv_normal_chol", (mu, l_cov))


def LkjCorrChol(eta: Any) -> Dist:
    return Dist("lkj_corr_chol", (eta,))


def exp(x: Any) -> Expr:
    return Expr(f"exp({_fmt_num(x)})")


def log(x: Any) -> Expr:
    return Expr(f"log({_fmt_num(x)})")


def tanh(x: Any) -> Expr:
    return Expr(f"tanh({_fmt_num(x)})")


def sigmoid(x: Any) -> Expr:
    return Expr(f"sigmoid({_fmt_num(x)})")


def select(cond: Any, then_e: Any, else_e: Any) -> Expr:
    return Expr(f"select({_fmt_num(cond)}, {_fmt_num(then_e)}, {_fmt_num(else_e)})")


def zeros(*dims: DimRef | str) -> Expr:
    ds = ", ".join(d.name if isinstance(d, DimRef) else str(d) for d in dims)
    return Expr(f"zeros({ds})")


def ones(*dims: DimRef | str) -> Expr:
    ds = ", ".join(d.name if isinstance(d, DimRef) else str(d) for d in dims)
    return Expr(f"ones({ds})")


def rbf(x: Any, alpha: Any, ell: Any) -> Expr:
    return Expr(f"rbf({_fmt_num(x)}, {_fmt_num(alpha)}, {_fmt_num(ell)})")


def diag(val: Any, dim: DimRef | str | None = None) -> Expr:
    if dim is None:
        return Expr(f"diag({_fmt_num(val)})")
    d = dim.name if isinstance(dim, DimRef) else str(dim)
    return Expr(f"diag({_fmt_num(val)}, {d})")


def dot(a: Any, b: Any) -> Expr:
    return Expr(f"dot({_fmt_num(a)}, {_fmt_num(b)})")


@dataclass
class _PlateBlock:
    var: str
    dim: str
    stmts: list[Any] = field(default_factory=list)


class ModelBuilder:
    """Context-manager builder capturing a declarative Numenomics model."""

    def __init__(self, name: str = "m", module: str | None = None) -> None:
        self.name = name
        self.module = module
        self._dims: list[DimRef] = []
        self._params: list[tuple[str, TypeSpec]] = []
        self._stmts: list[Any] = []
        self._stack: list[list[Any]] = [self._stmts]

    def __enter__(self) -> ModelBuilder:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        return None

    def dim_set(self, name: str, size: int | None = None) -> DimRef:
        d = DimRef(name=name, kind="set", static_size=size)
        self._dims.append(d)
        return d

    def dim_seq(self, name: str, size: int | None = None) -> DimRef:
        d = DimRef(name=name, kind="seq", static_size=size)
        self._dims.append(d)
        return d

    def dim_nested(
        self, name: str, parent: DimRef | str, map_var: str, size: int | None = None
    ) -> DimRef:
        p = parent.name if isinstance(parent, DimRef) else str(parent)
        d = DimRef(name=name, kind="nested", parent=p, map_var=map_var, static_size=size)
        self._dims.append(d)
        return d

    def data(self, name: str, ty: TypeSpec) -> Expr:
        self._params.append((name, ty))
        return Expr(name)

    def rv(
        self,
        name: str,
        dist: Dist,
        *,
        support: TypeSpec | None = None,
        index: Expr | tuple[Expr, ...] | None = None,
    ) -> Expr:
        if index is None:
            target = name
        elif isinstance(index, tuple):
            target = f"{name}[{', '.join(i.render() for i in index)}]"
        else:
            target = f"{name}[{index.render()}]"
        ty_part = f": {support.render()}" if support is not None else ""
        self._stack[-1].append(f"{target}{ty_part} ~ {dist.render()}")
        return Expr(name)

    def bind(self, name: str, expr: Any) -> Expr:
        self._stack[-1].append(f"{name} = {_fmt_num(expr)}")
        return Expr(name)

    def observe(self, value: Any, dist: Dist) -> None:
        self._stack[-1].append(f"observe {_fmt_num(value)} ~ {dist.render()}")

    def potential(self, scope: tuple[str, ...] | list[str], expr: Any) -> None:
        if scope:
            vars_str = ", ".join(str(v) for v in scope)
            self._stack[-1].append(f"potential({vars_str}) += {_fmt_num(expr)}")
        else:
            self._stack[-1].append(f"potential() += {_fmt_num(expr)}")

    def emit(self, name: str, expr: Any) -> None:
        self._stack[-1].append(f"emit {name} = {_fmt_num(expr)}")

    @contextmanager
    def plate(self, var: str, dim: DimRef | str) -> Iterator[Expr]:
        dim_name = dim.name if isinstance(dim, DimRef) else str(dim)
        blk = _PlateBlock(var=var, dim=dim_name)
        self._stack[-1].append(blk)
        self._stack.append(blk.stmts)
        try:
            yield Expr(var)
        finally:
            self._stack.pop()

    def export_num(self) -> str:
        """Ejects this model to canonical `.num` source text."""
        lines: list[str] = []
        if self.module:
            lines.append(f"module {self.module}")
            lines.append("")

        dim_part = (
            f"[{', '.join(d.format_decl() for d in self._dims)}]" if self._dims else ""
        )
        param_strs = [f"{n}: {t.render()}" for n, t in self._params]
        if len(param_strs) > 2:
            lines.append(f"model {self.name}{dim_part}(")
            for idx, p in enumerate(param_strs):
                comma = "," if idx + 1 < len(param_strs) else ""
                lines.append(f"    {p}{comma}")
            lines.append(") {")
        else:
            lines.append(f"model {self.name}{dim_part}({', '.join(param_strs)}) {{")

        self._render_stmts(self._stmts, indent=1, out=lines)
        lines.append("}")
        return "\n".join(lines) + "\n"

    def _render_stmts(self, stmts: list[Any], indent: int, out: list[str]) -> None:
        pad = "    " * indent
        for st in stmts:
            if isinstance(st, _PlateBlock):
                out.append(f"{pad}plate {st.var} in {st.dim} {{")
                self._render_stmts(st.stmts, indent + 1, out)
                out.append(f"{pad}}}")
            else:
                out.append(f"{pad}{st}")

    def check(self) -> dict[str, Any]:
        """Parse, lower, and Pass-0 check this model, returning structured JSON metadata."""
        source = self.export_num()
        native = _native_module()
        if native is not None and hasattr(native, "ppl_check"):
            return json.loads(native.ppl_check(source, self.name))
        return _cli_check(source, self.name)

    def format(self) -> str:
        """Return canonically formatted `.num` source text for this model."""
        source = self.export_num()
        native = _native_module()
        if native is not None and hasattr(native, "ppl_format"):
            return str(native.ppl_format(source))
        return _cli_format(source)

    def explain(
        self,
        data: Any | None = None,
        *,
        optimize: int = 6,
    ) -> dict[str, Any]:
        """Compile this model and return its RFC `explain()` report and decisions."""
        source = self.export_num()
        bound_data, _, _ = _resolve_data_for_model(data, source, self.name)
        data_json = json.dumps(bound_data)
        native = _native_module()
        if native is not None and hasattr(native, "ppl_explain"):
            return json.loads(native.ppl_explain(source, data_json, self.name, optimize))
        return _cli_explain(source, bound_data if data is not None else None, self.name, optimize)

    def sample(
        self,
        data: Any,
        *,
        chains: int = 4,
        warmup: int = 200,
        draws: int = 200,
        seed: int = 42,
        mode: str = "cascade",
    ) -> NumFit:
        """Compile, certify, and sample/approximate this model (`mode='cascade'` [default],
        `'nuts'`, `'pathfinder'`, `'laplace'`, or `'optimize'`), returning a `NumFit`."""
        return sample_num(
            self,
            data,
            model=self.name,
            chains=chains,
            warmup=warmup,
            draws=draws,
            seed=seed,
            mode=mode,
        )

    def optimize(
        self,
        data: Any,
        *,
        jacobian: bool = True,
        max_iters: int = 500,
        grad_tol: float = 1e-8,
        seed: int = 42,
    ) -> dict[str, Any]:
        """Compute an L-BFGS MAP (`jacobian=True`) or constrained penalized-MLE (`jacobian=False`)
        point estimate over this model."""
        return optimize_num(
            self,
            data,
            model=self.name,
            jacobian=jacobian,
            max_iters=max_iters,
            grad_tol=grad_tol,
            seed=seed,
        )

    def laplace(
        self,
        data: Any,
        *,
        draws: int = 1000,
        max_iters: int = 500,
        grad_tol: float = 1e-8,
        seed: int = 42,
    ) -> NumFit:
        """Compute a Laplace Gaussian approximation at the MAP mode and return a `NumFit`."""
        return laplace_num(
            self,
            data,
            model=self.name,
            draws=draws,
            max_iters=max_iters,
            grad_tol=grad_tol,
            seed=seed,
        )

    def pathfinder(
        self,
        data: Any,
        *,
        paths: int = 4,
        draws: int = 1000,
        draws_per_path: int = 0,
        max_evals_per_path: int = 0,
        seed: int = 42,
    ) -> NumFit:
        """Run multi-path Pathfinder with PSIS resampling and return a `NumFit`."""
        return pathfinder_num(
            self,
            data,
            model=self.name,
            paths=paths,
            draws=draws,
            draws_per_path=draws_per_path,
            max_evals_per_path=max_evals_per_path,
            seed=seed,
        )

    def sbc(
        self,
        data: Any,
        sims: int = 24,
        chains: int = 2,
        warmup: int = 80,
        draws: int = 80,
        seed: int = 42,
        primed_bounds: dict[str, tuple[float, float] | list[float]] | None = None,
        mode: str = "prior",
    ) -> dict[str, Any]:
        """Run Simulation-Based Calibration (Talts / Säilynoja / Modrák + Primed-Prior & Posterior SBC)."""
        if mode not in ("prior", "posterior"):
            raise ValueError(
                f"invalid SBC mode {mode!r} (expected 'prior' or 'posterior')"
            )
        source = self.export_num()
        bound_data, _, _ = _resolve_data_for_model(data, source, self.name)
        data_json = json.dumps(bound_data)
        primed_json = json.dumps(primed_bounds) if primed_bounds is not None else None
        native = _native_module()
        if native is not None and hasattr(native, "ppl_sbc"):
            return json.loads(
                native.ppl_sbc(
                    source,
                    data_json,
                    self.name,
                    sims,
                    chains,
                    warmup,
                    draws,
                    seed,
                    primed_json,
                    mode,
                )
            )
        if primed_bounds:
            raise RuntimeError(
                "primed_bounds requires the compiled `numenomics._numenomics` native extension"
            )
        return _cli_sbc(
            source, bound_data, self.name, sims, chains, warmup, draws, seed, mode=mode
        )

    def posterior_sbc(
        self,
        data: Any,
        sims: int = 24,
        chains: int = 2,
        warmup: int = 80,
        draws: int = 80,
        seed: int = 42,
    ) -> dict[str, Any]:
        """Run data-conditioned Posterior SBC (Säilynoja et al. 2025)."""
        return self.sbc(
            data,
            sims=sims,
            chains=chains,
            warmup=warmup,
            draws=draws,
            seed=seed,
            mode="posterior",
        )

    def audit(self, data: Any) -> dict[str, Any]:
        """Replay rewrite certificates and run differential Bayes-factorization audit."""
        source = self.export_num()
        bound_data, _, _ = _resolve_data_for_model(data, source, self.name)
        data_json = json.dumps(bound_data)
        native = _native_module()
        if native is not None and hasattr(native, "ppl_audit"):
            return json.loads(native.ppl_audit(source, data_json, self.name))
        return _cli_audit(source, bound_data, self.name)


class NumFit:
    """Self-contained versioned `.numfit` artifact (`schema_version = "numfit/v1"`)."""

    def __init__(
        self,
        payload: dict[str, Any],
        *,
        group_encodings: dict[str, list[str]] | None = None,
        dim_encodings: dict[str, list[str]] | None = None,
    ) -> None:
        version = payload.get("schema_version")
        if version != "numfit/v1":
            raise ValueError(
                f"unsupported NumFit schema_version {version!r} (expected 'numfit/v1')"
            )
        self._payload = payload
        raw_grp = group_encodings if group_encodings is not None else payload.get("group_encodings")
        raw_dim = dim_encodings if dim_encodings is not None else payload.get("dim_encodings")
        self._group_encodings: dict[str, list[str]] = (
            {str(k): list(v) for k, v in raw_grp.items()} if isinstance(raw_grp, dict) else {}
        )
        self._dim_encodings: dict[str, list[str]] = (
            {str(k): list(v) for k, v in raw_dim.items()} if isinstance(raw_dim, dict) else {}
        )
        if self._group_encodings:
            self._payload["group_encodings"] = {k: list(v) for k, v in self._group_encodings.items()}
        if self._dim_encodings:
            self._payload["dim_encodings"] = {k: list(v) for k, v in self._dim_encodings.items()}

    @property
    def group_encodings(self) -> dict[str, list[str]]:
        """Per-column hierarchical group label mapping when fitted from a tabular DataFrame."""
        return {k: list(v) for k, v in self._group_encodings.items()}

    @property
    def dim_encodings(self) -> dict[str, list[str]]:
        """Per-dimension hierarchical group label mapping when fitted from a tabular DataFrame."""
        return {k: list(v) for k, v in self._dim_encodings.items()}

    @property
    def schema_version(self) -> str:
        return str(self._payload["schema_version"])

    @property
    def model_name(self) -> str:
        return str(self._payload["model_name"])

    @property
    def model_hash(self) -> str:
        return str(self._payload["model_hash"])

    @property
    def num_source(self) -> str:
        return str(self._payload["num_source"])

    @property
    def dim_sizes(self) -> dict[str, int]:
        return dict(self._payload["dim_sizes"])

    @property
    def orig_dim(self) -> int:
        return int(self._payload["orig_dim"])

    @property
    def reduced_dim(self) -> int:
        return int(self._payload["reduced_dim"])

    @property
    def explain_text(self) -> str:
        return str(self._payload.get("explain_text", ""))

    @property
    def certificates_verified(self) -> int:
        return int(self._payload.get("certificates_verified", 0))

    @property
    def param_names(self) -> list[str]:
        return list(self._payload.get("param_names", []))

    @property
    def draws(self) -> list[list[float]]:
        return self._payload.get("draws", [])

    @property
    def summaries(self) -> list[dict[str, Any]]:
        return list(self._payload.get("summaries", []))

    @property
    def divergences(self) -> int:
        return int(self._payload.get("divergences", 0))

    @property
    def chains(self) -> int:
        return int(self._payload.get("chains", 0))

    @property
    def warmup(self) -> int:
        return int(self._payload.get("warmup", 0))

    @property
    def draws_per_chain(self) -> int:
        return int(self._payload.get("draws_per_chain", 0))

    @property
    def engine(self) -> str | None:
        val = self._payload.get("engine")
        return None if val is None else str(val)

    @property
    def route(self) -> str | None:
        val = self._payload.get("route")
        return None if val is None else str(val)

    @property
    def n_evals(self) -> int | None:
        val = self._payload.get("n_evals")
        return None if val is None else int(val)

    @property
    def warmup_evals(self) -> int | None:
        val = self._payload.get("warmup_evals")
        return None if val is None else int(val)

    @property
    def pareto_k(self) -> float | None:
        val = self._payload.get("pareto_k")
        return None if val is None else float(val)

    @property
    def elbo(self) -> float | None:
        val = self._payload.get("elbo")
        return None if val is None else float(val)

    @property
    def log_det_cov(self) -> float | None:
        val = self._payload.get("log_det_cov")
        return None if val is None else float(val)

    @property
    def laplace_log_z(self) -> float | None:
        val = self._payload.get("laplace_log_z")
        return None if val is None else float(val)

    @property
    def log_density_mode(self) -> float | None:
        val = self._payload.get("log_density_mode")
        return None if val is None else float(val)

    @property
    def grad_norm(self) -> float | None:
        val = self._payload.get("grad_norm")
        return None if val is None else float(val)

    @property
    def converged(self) -> bool | None:
        val = self._payload.get("converged")
        return None if val is None else bool(val)

    @property
    def hessian_method(self) -> str | None:
        val = self._payload.get("hessian_method")
        return None if val is None else str(val)

    @property
    def hessian_regularized(self) -> bool | None:
        val = self._payload.get("hessian_regularized")
        return None if val is None else bool(val)

    @property
    def target_ess_receipt(self) -> dict[str, Any] | None:
        val = self._payload.get("target_ess_receipt")
        return dict(val) if isinstance(val, dict) else None

    def to_dict(self) -> dict[str, Any]:
        """Return the underlying `numfit/v1` JSON-compatible dictionary."""
        return dict(self._payload)

    def to_json(self) -> str:
        """Serialize this `NumFit` artifact to a JSON string."""
        return json.dumps(self._payload)

    def save(self, path: str | Path) -> Path:
        """Persist this `NumFit` artifact as a `.numfit` JSON file."""
        dest = Path(path)
        dest.write_text(self.to_json(), encoding="utf-8")
        return dest

    @classmethod
    def from_json(cls, text: str) -> NumFit:
        """Deserialize and validate a `NumFit` artifact from a JSON string."""
        return cls(json.loads(text))

    @classmethod
    def load(cls, path: str | Path) -> NumFit:
        """Load and validate a persisted `.numfit` file from disk."""
        return cls.from_json(Path(path).read_text(encoding="utf-8"))

    def summary(self) -> list[dict[str, Any]]:
        """Return per-parameter posterior summaries and convergence diagnostics."""
        return self.summaries

    def predict(
        self,
        newdata: Any,
        *,
        allow_new_levels: bool = True,
        seed: int = 42,
        kind: str = "predict",
    ) -> dict[str, Any]:
        """Evaluate out-of-sample predictions (`linpred`, `epred`, or `predict`)."""
        if kind not in ("linpred", "epred", "predict"):
            raise ValueError(
                f"invalid predict kind {kind!r} (expected 'linpred', 'epred', or 'predict')"
            )
        bound_newdata, _, _ = _resolve_data_for_model(
            newdata,
            self.num_source,
            self.model_name,
            for_predict=True,
            known_dim_encodings=self._dim_encodings or None,
            fit_json=self.to_json(),
        )
        native = _native_module()
        if native is not None and hasattr(native, "ppl_predict"):
            return json.loads(
                native.ppl_predict(
                    self.to_json(),
                    json.dumps(bound_newdata),
                    bool(allow_new_levels),
                    int(seed),
                    kind,
                )
            )
        return _cli_predict(
            self, bound_newdata, allow_new_levels=allow_new_levels, seed=seed, kind=kind
        )

    def posterior_linpred(
        self,
        newdata: Any,
        *,
        allow_new_levels: bool = True,
        seed: int = 42,
    ) -> dict[str, Any]:
        """Return linear-predictor draws on the link scale (`kind='linpred'`)."""
        return self.predict(
            newdata, allow_new_levels=allow_new_levels, seed=seed, kind="linpred"
        )

    def posterior_epred(
        self,
        newdata: Any,
        *,
        allow_new_levels: bool = True,
        seed: int = 42,
    ) -> dict[str, Any]:
        """Return expected posterior predictive draws on the response scale (`kind='epred'`)."""
        return self.predict(
            newdata, allow_new_levels=allow_new_levels, seed=seed, kind="epred"
        )

    def posterior_predict(
        self,
        newdata: Any,
        *,
        allow_new_levels: bool = True,
        seed: int = 42,
    ) -> dict[str, Any]:
        """Return posterior predictive draws including observation noise (`kind='predict'`)."""
        return self.predict(
            newdata, allow_new_levels=allow_new_levels, seed=seed, kind="predict"
        )

    def loo(self, data: Any) -> dict[str, Any]:
        """Compute PSIS-LOO-CV diagnostics (native extension with CLI fallback)."""
        bound_data = _resolve_data_for_fit(self, data, op="loo")
        native = _native_module()
        if native is not None and hasattr(native, "ppl_loo"):
            return json.loads(native.ppl_loo(self.to_json(), json.dumps(bound_data)))
        return _cli_loo(self, bound_data)

    def priorsense(self, data: Any, alpha: float = 1.05) -> dict[str, Any]:
        """Compute power-scaling prior sensitivity diagnostics (native extension with CLI fallback)."""
        bound_data = _resolve_data_for_fit(self, data, op="priorsense")
        native = _native_module()
        if native is not None and hasattr(native, "ppl_priorsense"):
            return json.loads(
                native.ppl_priorsense(self.to_json(), json.dumps(bound_data), float(alpha))
            )
        return _cli_priorsense(self, bound_data, alpha)

    def to_arviz(
        self,
        *,
        data: dict[str, Any] | None = None,
        coords: dict[str, Any] | None = None,
        dims: dict[str, Any] | None = None,
        log_likelihood: dict[str, Any] | None = None,
        observed_data: dict[str, Any] | None = None,
        sample_stats: dict[str, Any] | None = None,
    ) -> Any:
        """Convert this `NumFit` artifact into an `arviz.InferenceData` object."""
        from .arviz import to_arviz

        return to_arviz(
            self,
            data=data,
            coords=coords,
            dims=dims,
            log_likelihood=log_likelihood,
            observed_data=observed_data,
            sample_stats=sample_stats,
        )

    def __repr__(self) -> str:
        return (
            f"NumFit(model={self.model_name!r}, hash={self.model_hash[:12]!r}, "
            f"dims={self.orig_dim}->{self.reduced_dim}, draws={len(self.draws)})"
        )


def loo_compare(named_loos: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Compare PSIS-LOO results and compute Yao et al. (2018) Bayesian stacking weights."""
    native = _native_module()
    if native is not None and hasattr(native, "ppl_loo_compare"):
        return json.loads(native.ppl_loo_compare(json.dumps(named_loos)))
    return _cli_loo_compare(named_loos)


def import_stan(
    stan_source: str,
    *,
    module_name: str | None = None,
    model_name: str | None = None,
) -> dict[str, Any]:
    """Translate a supported Stan / `brms` `.stan` program into canonical `.num` source."""
    native = _native_module()
    if native is not None and hasattr(native, "ppl_import_stan"):
        return json.loads(native.ppl_import_stan(stan_source, module_name, model_name))
    raise RuntimeError(
        "import_stan() requires the compiled `numenomics._numenomics` native extension"
    )


def _native_module() -> Any | None:
    try:
        from . import _numenomics

        return _numenomics
    except ImportError:
        return None


def _find_cli_binary() -> str:
    found = shutil.which("numenomics")
    if found:
        return found
    repo_root = Path(__file__).resolve().parents[3]
    for profile in ("release", "release-fast", "debug"):
        candidate = repo_root / "target" / profile / "numenomics"
        if candidate.is_file():
            return str(candidate)
    raise RuntimeError(
        "neither `numenomics._numenomics` native extension nor `numenomics` CLI binary was found"
    )


def _run_cli(args: list[str], *, allow_nonzero_json: bool = False) -> str:
    cli = _find_cli_binary()
    proc = subprocess.run([cli, *args], capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        if allow_nonzero_json and proc.stderr.strip().startswith("{"):
            return proc.stderr
        detail = proc.stderr.strip() or proc.stdout.strip()
        raise RuntimeError(f"numenomics CLI failed ({proc.returncode}): {detail}")
    return proc.stdout


def _cli_check(source: str, model_name: str | None) -> dict[str, Any]:
    with tempfile.TemporaryDirectory() as tmp:
        src_path = Path(tmp) / "model.num"
        src_path.write_text(source, encoding="utf-8")
        args = ["check", str(src_path), "--json"]
        if model_name:
            args.extend(["--model", model_name])
        return json.loads(_run_cli(args, allow_nonzero_json=True))


def _cli_format(source: str) -> str:
    with tempfile.TemporaryDirectory() as tmp:
        src_path = Path(tmp) / "model.num"
        src_path.write_text(source, encoding="utf-8")
        return _run_cli(["fmt", str(src_path)])


def _cli_explain(
    source: str,
    data: dict[str, Any] | None,
    model_name: str | None,
    optimize: int,
) -> dict[str, Any]:
    with tempfile.TemporaryDirectory() as tmp:
        src_path = Path(tmp) / "model.num"
        src_path.write_text(source, encoding="utf-8")
        args = ["explain", str(src_path), "--optimize", str(optimize), "--json"]
        if model_name:
            args.extend(["--model", model_name])
        if data is not None:
            data_path = Path(tmp) / "data.json"
            data_path.write_text(json.dumps(data), encoding="utf-8")
            args.extend(["--data", str(data_path)])
        return json.loads(_run_cli(args))


def _cli_sample(
    source: str,
    data: dict[str, Any],
    model_name: str | None,
    chains: int,
    warmup: int,
    draws: int,
    seed: int,
    *,
    mode: str = "cascade",
    target_ess: int | None = None,
    target_ess_mode: str | None = None,
    topology: str | None = None,
) -> NumFit:
    with tempfile.TemporaryDirectory() as tmp:
        src_path = Path(tmp) / "model.num"
        data_path = Path(tmp) / "data.json"
        fit_path = Path(tmp) / "fit.numfit"
        src_path.write_text(source, encoding="utf-8")
        data_path.write_text(json.dumps(data), encoding="utf-8")
        args = [
            "sample",
            str(src_path),
            "--data",
            str(data_path),
            "--mode",
            mode,
            "--chains",
            str(chains),
            "--warmup",
            str(warmup),
            "--draws",
            str(draws),
            "--seed",
            str(seed),
            "--save-fit",
            str(fit_path),
        ]
        if target_ess is not None:
            args.extend(["--target-ess", str(int(target_ess))])
        if target_ess_mode is not None:
            args.extend(["--target-ess-mode", str(target_ess_mode)])
        if topology is not None:
            args.extend(["--topology", str(topology)])
        if model_name:
            args.extend(["--model", model_name])
        _run_cli(args)
        return NumFit.load(fit_path)


def _cli_optimize(
    source: str,
    data: dict[str, Any],
    model_name: str | None,
    *,
    jacobian: bool = True,
    max_iters: int = 500,
    grad_tol: float = 1e-8,
    seed: int = 42,
) -> dict[str, Any]:
    with tempfile.TemporaryDirectory() as tmp:
        src_path = Path(tmp) / "model.num"
        data_path = Path(tmp) / "data.json"
        src_path.write_text(source, encoding="utf-8")
        data_path.write_text(json.dumps(data), encoding="utf-8")
        args = [
            "optimize",
            str(src_path),
            "--data",
            str(data_path),
            "--jacobian" if jacobian else "--no-jacobian",
            "--max-iters",
            str(max_iters),
            "--grad-tol",
            str(grad_tol),
            "--seed",
            str(seed),
            "--json",
        ]
        if model_name:
            args.extend(["--model", model_name])
        return json.loads(_run_cli(args))


def _cli_laplace(
    source: str,
    data: dict[str, Any],
    model_name: str | None,
    *,
    draws: int = 1000,
    max_iters: int = 500,
    grad_tol: float = 1e-8,
    seed: int = 42,
) -> NumFit:
    with tempfile.TemporaryDirectory() as tmp:
        src_path = Path(tmp) / "model.num"
        data_path = Path(tmp) / "data.json"
        fit_path = Path(tmp) / "fit.numfit"
        src_path.write_text(source, encoding="utf-8")
        data_path.write_text(json.dumps(data), encoding="utf-8")
        args = [
            "laplace",
            str(src_path),
            "--data",
            str(data_path),
            "--draws",
            str(draws),
            "--max-iters",
            str(max_iters),
            "--grad-tol",
            str(grad_tol),
            "--seed",
            str(seed),
            "--save-fit",
            str(fit_path),
        ]
        if model_name:
            args.extend(["--model", model_name])
        _run_cli(args)
        return NumFit.load(fit_path)


def _cli_pathfinder(
    source: str,
    data: dict[str, Any],
    model_name: str | None,
    *,
    paths: int = 4,
    draws: int = 1000,
    draws_per_path: int = 0,
    max_evals_per_path: int = 0,
    seed: int = 42,
) -> NumFit:
    with tempfile.TemporaryDirectory() as tmp:
        src_path = Path(tmp) / "model.num"
        data_path = Path(tmp) / "data.json"
        fit_path = Path(tmp) / "fit.numfit"
        src_path.write_text(source, encoding="utf-8")
        data_path.write_text(json.dumps(data), encoding="utf-8")
        args = [
            "pathfinder",
            str(src_path),
            "--data",
            str(data_path),
            "--paths",
            str(paths),
            "--draws",
            str(draws),
            "--draws-per-path",
            str(draws_per_path),
            "--max-evals-per-path",
            str(max_evals_per_path),
            "--seed",
            str(seed),
            "--save-fit",
            str(fit_path),
        ]
        if model_name:
            args.extend(["--model", model_name])
        _run_cli(args)
        return NumFit.load(fit_path)


def _cli_sbc(
    source: str,
    data: dict[str, Any],
    model_name: str | None,
    sims: int,
    chains: int,
    warmup: int,
    draws: int,
    seed: int,
    *,
    mode: str = "prior",
) -> dict[str, Any]:
    with tempfile.TemporaryDirectory() as tmp:
        src_path = Path(tmp) / "model.num"
        data_path = Path(tmp) / "data.json"
        src_path.write_text(source, encoding="utf-8")
        data_path.write_text(json.dumps(data), encoding="utf-8")
        args = [
            "sbc",
            str(src_path),
            "--data",
            str(data_path),
            "--mode",
            mode,
            "--sims",
            str(sims),
            "--chains",
            str(chains),
            "--warmup",
            str(warmup),
            "--draws",
            str(draws),
            "--seed",
            str(seed),
            "--json",
        ]
        if model_name:
            args.extend(["--model", model_name])
        return json.loads(_run_cli(args, allow_nonzero_json=True))


def _cli_predict(
    fit: NumFit,
    newdata: dict[str, Any],
    *,
    allow_new_levels: bool = True,
    seed: int = 42,
    kind: str = "predict",
) -> dict[str, Any]:
    with tempfile.TemporaryDirectory() as tmp:
        fit_path = Path(tmp) / "fit.numfit"
        newdata_path = Path(tmp) / "newdata.json"
        fit.save(fit_path)
        newdata_path.write_text(json.dumps(newdata), encoding="utf-8")
        args = [
            "predict",
            str(fit_path),
            "--newdata",
            str(newdata_path),
            "--kind",
            kind,
            "--allow-new-levels" if allow_new_levels else "--no-allow-new-levels",
            "--seed",
            str(seed),
            "--json",
        ]
        return json.loads(_run_cli(args))


def _cli_loo(fit: NumFit, data: dict[str, Any]) -> dict[str, Any]:
    with tempfile.TemporaryDirectory() as tmp:
        fit_path = Path(tmp) / "fit.numfit"
        data_path = Path(tmp) / "data.json"
        fit.save(fit_path)
        data_path.write_text(json.dumps(data), encoding="utf-8")
        args = ["loo", str(fit_path), "--data", str(data_path), "--json"]
        return json.loads(_run_cli(args, allow_nonzero_json=True))


def _cli_loo_compare(named_loos: dict[str, dict[str, Any]]) -> dict[str, Any]:
    with tempfile.TemporaryDirectory() as tmp:
        loos_path = Path(tmp) / "loos.json"
        loos_path.write_text(json.dumps(named_loos), encoding="utf-8")
        doc = json.loads(_run_cli(["loo-compare", "--loos", str(loos_path), "--json"]))
        return {
            "comparison": doc["comparison"],
            "stacking_weights": doc["stacking_weights"],
        }


def _cli_priorsense(fit: NumFit, data: dict[str, Any], alpha: float) -> dict[str, Any]:
    with tempfile.TemporaryDirectory() as tmp:
        fit_path = Path(tmp) / "fit.numfit"
        data_path = Path(tmp) / "data.json"
        fit.save(fit_path)
        data_path.write_text(json.dumps(data), encoding="utf-8")
        args = [
            "priorsense",
            str(fit_path),
            "--data",
            str(data_path),
            "--alpha",
            str(alpha),
            "--json",
        ]
        return json.loads(_run_cli(args, allow_nonzero_json=True))


def _cli_audit(
    source: str,
    data: dict[str, Any],
    model_name: str | None,
) -> dict[str, Any]:
    with tempfile.TemporaryDirectory() as tmp:
        src_path = Path(tmp) / "model.num"
        data_path = Path(tmp) / "data.json"
        src_path.write_text(source, encoding="utf-8")
        data_path.write_text(json.dumps(data), encoding="utf-8")
        args = ["audit", str(src_path), "--data", str(data_path), "--json"]
        if model_name:
            args.extend(["--model", model_name])
        return json.loads(_run_cli(args, allow_nonzero_json=True))


def _as_source_and_model(
    source_or_model: ModelBuilder | dict[str, Any] | str,
    model_name: str | None = None,
) -> tuple[str, str | None]:
    if isinstance(source_or_model, ModelBuilder):
        return source_or_model.export_num(), model_name or source_or_model.name
    if isinstance(source_or_model, dict) and isinstance(source_or_model.get("num_source"), str):
        inferred = source_or_model.get("model_name")
        return source_or_model["num_source"], model_name or (
            str(inferred) if inferred else None
        )
    if isinstance(source_or_model, str):
        return source_or_model, model_name
    raise TypeError(
        "expected a ModelBuilder, an import_stan() dict, or a `.num` source string"
    )


_VALID_INFERENCE_MODES = ("cascade", "nuts", "pathfinder", "laplace", "optimize", "map")


def _resolve_data_for_model(
    data: Any,
    source: str,
    model_name: str | None,
    *,
    for_predict: bool = False,
    known_dim_encodings: dict[str, list[str]] | None = None,
    fit_json: str | None = None,
) -> tuple[dict[str, Any], dict[str, list[str]], dict[str, list[str]]]:
    from .tabular import (
        TabularDataResult,
        is_tabular,
        prepare_tabular_data,
        validate_tabular_result_for_predict,
    )

    if data is None:
        return {}, {}, {}
    if isinstance(data, TabularDataResult):
        if for_predict:
            validate_tabular_result_for_predict(data, known_dim_encodings)
        return data.data, data.group_encodings, data.dim_encodings
    if is_tabular(data):
        res = prepare_tabular_data(
            data,
            source,
            model=model_name,
            known_dim_encodings=known_dim_encodings,
            for_predict=for_predict,
            fit_json=fit_json,
        )
        return res.data, res.group_encodings, res.dim_encodings
    if isinstance(data, dict):
        return data, {}, {}
    raise TypeError(
        f"expected data to be a dict, TabularDataResult, or tabular DataFrame/Table, "
        f"got {type(data).__name__}"
    )


def _validate_no_unseen_dim_encodings(
    train_encodings: dict[str, list[str]],
    got_encodings: dict[str, list[str]],
    op: str,
) -> None:
    for dim_name, got_levels in got_encodings.items():
        train_levels = train_encodings.get(dim_name)
        if train_levels is None:
            raise ValueError(
                f"{op}() cannot encode categorical/string group labels for index dimension "
                f"`{dim_name}` without a persisted training dictionary (`dim_encodings` missing "
                f"for `{dim_name}`)"
            )
        expected = list(train_levels)
        actual = list(got_levels)
        if len(actual) > len(expected) and actual[: len(expected)] == expected:
            unseen = actual[len(expected) :]
            raise ValueError(
                f"{op}() rejected unseen level(s) {unseen!r} for index dimension `{dim_name}` "
                f"(training levels: {expected!r})"
            )
        if actual != expected:
            raise ValueError(
                f"{op}() group encoding mismatch for index dimension `{dim_name}` "
                f"(expected {expected!r}, got {actual!r})"
            )


def _resolve_data_for_fit(fit: NumFit, data: Any, *, op: str) -> dict[str, Any]:
    bound_data, _, dim_enc = _resolve_data_for_model(
        data,
        fit.num_source,
        fit.model_name,
        for_predict=True,
        known_dim_encodings=fit.dim_encodings or None,
        fit_json=fit.to_json(),
    )
    if dim_enc:
        _validate_no_unseen_dim_encodings(fit.dim_encodings, dim_enc, op)
    return bound_data


def _attach_tabular_encodings(
    fit: NumFit,
    group_encodings: dict[str, list[str]],
    dim_encodings: dict[str, list[str]],
) -> NumFit:
    if group_encodings:
        copied_grp = {k: list(v) for k, v in group_encodings.items()}
        fit._group_encodings = copied_grp
        fit._payload["group_encodings"] = {k: list(v) for k, v in copied_grp.items()}
    if dim_encodings:
        copied_dim = {k: list(v) for k, v in dim_encodings.items()}
        fit._dim_encodings = copied_dim
        fit._payload["dim_encodings"] = {k: list(v) for k, v in copied_dim.items()}
    return fit


def sample_num(
    source_or_model: ModelBuilder | dict[str, Any] | str,
    data: Any | None = None,
    *,
    model: str | None = None,
    chains: int = 4,
    warmup: int = 200,
    draws: int = 200,
    seed: int = 42,
    mode: str = "cascade",
    target_ess: int | None = None,
    target_ess_mode: str | None = None,
    topology: str | None = None,
) -> NumFit:
    """Compile, certify, and sample/approximate a `.num` model (`mode='cascade'` [default],
    `'nuts'`, `'pathfinder'`, `'laplace'`, or `'optimize'`), returning a `NumFit`.

    Passing `target_ess=400` (with optional `target_ess_mode` and `topology`) enables the
    zero-bias adaptive-horizon & auto-topology engine (`#392` Part 2).
    """
    norm_mode = mode.strip().lower()
    if norm_mode not in _VALID_INFERENCE_MODES:
        raise ValueError(
            f"invalid inference mode {mode!r} (expected one of {_VALID_INFERENCE_MODES})"
        )
    source, mname = _as_source_and_model(source_or_model, model)
    bound_data, group_enc, dim_enc = _resolve_data_for_model(data, source, mname)
    data_json = json.dumps(bound_data)
    native = _native_module()
    if native is not None and hasattr(native, "ppl_sample"):
        if target_ess is None and target_ess_mode is None and topology is None:
            fit_json = native.ppl_sample(
                source, data_json, mname, chains, warmup, draws, seed, norm_mode
            )
        else:
            fit_json = native.ppl_sample(
                source,
                data_json,
                mname,
                chains,
                warmup,
                draws,
                seed,
                norm_mode,
                None if target_ess is None else int(target_ess),
                target_ess_mode,
                topology,
            )
        return _attach_tabular_encodings(NumFit.from_json(fit_json), group_enc, dim_enc)
    fit = _cli_sample(
        source,
        bound_data,
        mname,
        chains,
        warmup,
        draws,
        seed,
        mode=norm_mode,
        target_ess=target_ess,
        target_ess_mode=target_ess_mode,
        topology=topology,
    )
    return _attach_tabular_encodings(fit, group_enc, dim_enc)


sample = sample_num


def optimize_num(
    source_or_model: ModelBuilder | dict[str, Any] | str,
    data: Any | None = None,
    *,
    model: str | None = None,
    jacobian: bool = True,
    max_iters: int = 500,
    grad_tol: float = 1e-8,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute an L-BFGS MAP (`jacobian=True`) or constrained penalized-MLE (`jacobian=False`)
    point estimate over a `.num` model, returning mode parameters, emits, and diagnostics."""
    source, mname = _as_source_and_model(source_or_model, model)
    bound_data, _, _ = _resolve_data_for_model(data, source, mname)
    data_json = json.dumps(bound_data)
    native = _native_module()
    if native is not None and hasattr(native, "ppl_optimize"):
        return json.loads(
            native.ppl_optimize(
                source,
                data_json,
                mname,
                bool(jacobian),
                int(max_iters),
                float(grad_tol),
                int(seed),
            )
        )
    return _cli_optimize(
        source,
        bound_data,
        mname,
        jacobian=jacobian,
        max_iters=max_iters,
        grad_tol=grad_tol,
        seed=seed,
    )


def laplace_num(
    source_or_model: ModelBuilder | dict[str, Any] | str,
    data: Any | None = None,
    *,
    model: str | None = None,
    draws: int = 1000,
    max_iters: int = 500,
    grad_tol: float = 1e-8,
    seed: int = 42,
) -> NumFit:
    """Compute a Laplace Gaussian approximation at the MAP mode (unconditionally including
    the Pass 6 support bijector log-Jacobian) and return a `NumFit` carrying constrained
    draws, reconstructed latents, emits, `log_det_cov`, `hessian_method`,
    `hessian_regularized`, and (when sound) `laplace_log_z`."""
    source, mname = _as_source_and_model(source_or_model, model)
    bound_data, group_enc, dim_enc = _resolve_data_for_model(data, source, mname)
    data_json = json.dumps(bound_data)
    native = _native_module()
    if native is not None and hasattr(native, "ppl_laplace"):
        fit_json = native.ppl_laplace(
            source,
            data_json,
            mname,
            int(draws),
            int(max_iters),
            float(grad_tol),
            int(seed),
        )
        return _attach_tabular_encodings(NumFit.from_json(fit_json), group_enc, dim_enc)
    fit = _cli_laplace(
        source,
        bound_data,
        mname,
        draws=draws,
        max_iters=max_iters,
        grad_tol=grad_tol,
        seed=seed,
    )
    return _attach_tabular_encodings(fit, group_enc, dim_enc)


def pathfinder_num(
    source_or_model: ModelBuilder | dict[str, Any] | str,
    data: Any | None = None,
    *,
    model: str | None = None,
    paths: int = 4,
    draws: int = 1000,
    draws_per_path: int = 0,
    max_evals_per_path: int = 0,
    seed: int = 42,
) -> NumFit:
    """Run multi-path Pathfinder with PSIS importance resampling and return a `NumFit`
    carrying constrained draws, reconstructed latents, emits, `pareto_k`, and `elbo`."""
    source, mname = _as_source_and_model(source_or_model, model)
    bound_data, group_enc, dim_enc = _resolve_data_for_model(data, source, mname)
    data_json = json.dumps(bound_data)
    native = _native_module()
    if native is not None and hasattr(native, "ppl_pathfinder"):
        fit_json = native.ppl_pathfinder(
            source,
            data_json,
            mname,
            int(paths),
            int(draws),
            int(draws_per_path),
            int(max_evals_per_path),
            int(seed),
        )
        return _attach_tabular_encodings(NumFit.from_json(fit_json), group_enc, dim_enc)
    fit = _cli_pathfinder(
        source,
        bound_data,
        mname,
        paths=paths,
        draws=draws,
        draws_per_path=draws_per_path,
        max_evals_per_path=max_evals_per_path,
        seed=seed,
    )
    return _attach_tabular_encodings(fit, group_enc, dim_enc)


def model(name: str = "m", module: str | None = None) -> ModelBuilder:
    """Starts a `with model(...) as m:` declarative Numenomics model block."""
    return ModelBuilder(name=name, module=module)


def export_num(m: ModelBuilder) -> str:
    """Ejects a `ModelBuilder` to canonical `.num` source text."""
    return m.export_num()

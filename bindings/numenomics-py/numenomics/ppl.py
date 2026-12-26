"""Numenomics PPL v2 — Thin Python AST-capture builder (`with model(...)` + `export_num()`).

`.num` owns the semantics: this builder constructs pure symbolic expression and
statement trees (zero Python callbacks during density evaluation) and emits
canonical `.num` text via `export_num()` whose lowered `Model` IR hash is
byte-identical to `.num` and R.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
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
        if val.is_integer() and abs(val) < 1e15:
            return f"{int(val)}"
        return repr(val)
    raise TypeError(f"unsupported literal in numenomics expression: {val!r}")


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


@dataclass(frozen=True)
class Expr:
    """Pure symbolic expression node lowering directly to `.num`."""

    text: str

    def render(self) -> str:
        return self.text

    def __getitem__(self, item: Any) -> Expr:
        items = item if isinstance(item, tuple) else (item,)
        idxs = ", ".join(_fmt_num(x) for x in items)
        return Expr(f"{self.text}[{idxs}]")

    def __neg__(self) -> Expr:
        return Expr(f"-{self.text}")

    def __add__(self, other: Any) -> Expr:
        return Expr(f"{self.text} + {_fmt_num(other)}")

    def __radd__(self, other: Any) -> Expr:
        return Expr(f"{_fmt_num(other)} + {self.text}")

    def __sub__(self, other: Any) -> Expr:
        return Expr(f"{self.text} - {_fmt_num(other)}")

    def __rsub__(self, other: Any) -> Expr:
        return Expr(f"{_fmt_num(other)} - {self.text}")

    def __mul__(self, other: Any) -> Expr:
        return Expr(f"{self.text} * {_fmt_num(other)}")

    def __rmul__(self, other: Any) -> Expr:
        return Expr(f"{_fmt_num(other)} * {self.text}")

    def __truediv__(self, other: Any) -> Expr:
        return Expr(f"{self.text} / {_fmt_num(other)}")

    def __rtruediv__(self, other: Any) -> Expr:
        return Expr(f"{_fmt_num(other)} / {self.text}")

    def __pow__(self, other: Any) -> Expr:
        return Expr(f"{self.text} ^ {_fmt_num(other)}")

    def __matmul__(self, other: Any) -> Expr:
        return Expr(f"{self.text} @ {_fmt_num(other)}")

    def eq(self, other: Any) -> Expr:
        return Expr(f"{self.text} == {_fmt_num(other)}")


@dataclass(frozen=True)
class Dist:
    """Symbolic probability distribution call."""

    name: str
    args: tuple[Any, ...]

    def render(self) -> str:
        rendered = ", ".join(_fmt_num(a) for a in self.args)
        return f"{self.name}({rendered})"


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


def BernoulliLogit(eta: Any) -> Dist:
    return Dist("bernoulli_logit", (eta,))


def PoissonLog(eta: Any) -> Dist:
    return Dist("poisson_log", (eta,))


def Categorical(probs: Any) -> Dist:
    return Dist("categorical", (probs,))


def Dirichlet(alpha: Any) -> Dist:
    return Dist("dirichlet", (alpha,))


def MvNormal(mu: Any, cov: Any) -> Dist:
    return Dist("mv_normal", (mu, cov))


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


@dataclass
class _PlateBlock:
    var: str
    dim: str
    stmts: list[Any] = field(default_factory=list)


class ModelBuilder:
    """Context-manager builder capturing a declarative Numenomics model."""

    def __init__(self, name: str = "model", module: str | None = None) -> None:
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


def model(name: str = "model", module: str | None = None) -> ModelBuilder:
    """Starts a `with model(...) as m:` declarative Numenomics model block."""
    return ModelBuilder(name=name, module=module)


def export_num(m: ModelBuilder) -> str:
    """Ejects a `ModelBuilder` to canonical `.num` source text."""
    return m.export_num()

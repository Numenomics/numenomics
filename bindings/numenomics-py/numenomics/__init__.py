"""Python bindings and declarative PPL builder for Numenomics."""

import re as _re
from importlib.metadata import PackageNotFoundError as _PackageNotFoundError
from importlib.metadata import version as _pkg_version
from pathlib import Path as _Path


def _resolve_version() -> str:
    try:
        return _pkg_version("numenomics")
    except _PackageNotFoundError:
        pyproject = _Path(__file__).resolve().parent.parent / "pyproject.toml"
        if pyproject.is_file():
            text = pyproject.read_text(encoding="utf-8")
            m = _re.search(r'(?m)^version\s*=\s*"([^"]+)"', text)
            if m:
                return m.group(1)
        return "0.0.0+unknown"


__version__: str = _resolve_version()

from .arviz import to_arviz
from .import_numpyro import (
    UnsupportedNumPyroModelError,
    from_numpyro,
    lower_numpyro,
)
from .import_pymc import (
    PyMcData,
    PyMcDeterministic,
    PyMcExpr,
    PyMcModel,
    PyMcPotential,
    PyMcRV,
    from_pymc,
)
from .jax_backend import sample_jax
from .ppl import (
    BernoulliLogit,
    Beta,
    Bool,
    Categorical,
    CholCorr,
    DimRef,
    Dirichlet,
    Dist,
    Exponential,
    Expr,
    Finite,
    Gamma,
    HalfCauchy,
    HalfNormal,
    Index,
    Int,
    Interval,
    LkjCorrChol,
    Lower,
    ModelBuilder,
    MvNormal,
    MvNormalChol,
    NegBinomial2Log,
    Normal,
    NumFit,
    Ordered,
    Pareto,
    PoissonLog,
    Positive,
    Real,
    Simplex,
    StudentT,
    TypeSpec,
    Uniform,
    Unit,
    Upper,
    diag,
    dot,
    exp,
    export_num,
    import_stan,
    laplace_num,
    log,
    loo_compare,
    model,
    ones,
    optimize_num,
    pathfinder_num,
    rbf,
    sample,
    sample_num,
    select,
    sigmoid,
    tanh,
    zeros,
)
from . import sbi
from .sbi import Prism, compare_models, escalate, verify_artifact, verify_policy
from .tabular import TabularDataResult, is_tabular, prepare_tabular_data

__all__ = [
    "BernoulliLogit",
    "Beta",
    "Bool",
    "Categorical",
    "CholCorr",
    "DimRef",
    "Dirichlet",
    "Dist",
    "Exponential",
    "Expr",
    "Finite",
    "Gamma",
    "HalfCauchy",
    "HalfNormal",
    "Index",
    "Int",
    "Interval",
    "LkjCorrChol",
    "Lower",
    "ModelBuilder",
    "MvNormal",
    "MvNormalChol",
    "NegBinomial2Log",
    "Normal",
    "NumFit",
    "Ordered",
    "Pareto",
    "PoissonLog",
    "Positive",
    "Prism",
    "PyMcData",
    "PyMcDeterministic",
    "PyMcExpr",
    "PyMcModel",
    "PyMcPotential",
    "PyMcRV",
    "Real",
    "Simplex",
    "StudentT",
    "TabularDataResult",
    "TypeSpec",
    "Uniform",
    "Unit",
    "UnsupportedNumPyroModelError",
    "Upper",
    "__version__",
    "compare_models",
    "diag",
    "dot",
    "escalate",
    "exp",
    "export_num",
    "from_numpyro",
    "from_pymc",
    "import_stan",
    "is_tabular",
    "laplace_num",
    "log",
    "loo_compare",
    "lower_numpyro",
    "model",
    "ones",
    "optimize_num",
    "pathfinder_num",
    "prepare_tabular_data",
    "rbf",
    "sample",
    "sample_jax",
    "sample_num",
    "sbi",
    "select",
    "sigmoid",
    "tanh",
    "to_arviz",
    "verify_artifact",
    "verify_policy",
    "zeros",
]

try:
    from ._numenomics import (
        ppl_audit,
        ppl_bind_tabular,
        ppl_bind_tabular_predict,
        ppl_check,
        ppl_explain,
        ppl_format,
        ppl_import_stan,
        ppl_laplace,
        ppl_log_density,
        ppl_log_likelihood,
        ppl_loo,
        ppl_loo_compare,
        ppl_optimize,
        ppl_pathfinder,
        ppl_predict,
        ppl_priorsense,
        ppl_sample,
        ppl_sbc,
        run_callback_nuts,
        run_coalescence_golden,
        run_importance_golden,
        run_jet_sheaf_golden,
        run_nuts_golden,
        run_stan_nuts,
        sbi_compare_json,
        sbi_diagnose_json,
        sbi_fit_json,
        sbi_log_prob_json,
        sbi_prior_shift_json,
        sbi_sample_json,
        sbi_verify_json,
    )

    __all__ += [
        "ppl_audit",
        "ppl_bind_tabular",
        "ppl_bind_tabular_predict",
        "ppl_check",
        "ppl_explain",
        "ppl_format",
        "ppl_import_stan",
        "ppl_laplace",
        "ppl_log_density",
        "ppl_log_likelihood",
        "ppl_loo",
        "ppl_loo_compare",
        "ppl_optimize",
        "ppl_pathfinder",
        "ppl_predict",
        "ppl_priorsense",
        "ppl_sample",
        "ppl_sbc",
        "run_callback_nuts",
        "run_coalescence_golden",
        "run_importance_golden",
        "run_jet_sheaf_golden",
        "run_nuts_golden",
        "run_stan_nuts",
        "sbi_compare_json",
        "sbi_diagnose_json",
        "sbi_fit_json",
        "sbi_log_prob_json",
        "sbi_prior_shift_json",
        "sbi_sample_json",
        "sbi_verify_json",
    ]
except ImportError:
    # Allow pure-Python model construction + export_num() without a built wheel.
    pass

try:
    from ._numenomics import sbi_escalate_json, sbi_verify_policy_json

    __all__ += ["sbi_escalate_json", "sbi_verify_policy_json"]
except ImportError:
    # Keep existing native exports intact if a stale compiled extension lacks policy symbols.
    pass

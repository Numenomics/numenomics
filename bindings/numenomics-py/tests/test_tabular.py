"""Tests for v0.10.0 Tabular Data Inputs in Python (zero hard dependency on pandas/polars/pyarrow)."""

from __future__ import annotations

import ctypes
import json
import math
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

import numenomics
from numenomics import (
    Index,
    Normal,
    Positive,
    Real,
    TabularDataResult,
    is_tabular,
    model,
    ppl,
    prepare_tabular_data,
)
from numenomics.tabular import _ArrowArray, _ArrowArrayStream, _ArrowSchema

SCHOOLS_NUM = """
model schools[School, Obs](
    school: index[School][Obs],
    y: real[Obs]
) {
    mu ~ normal(0, 5)
    tau: positive ~ half_normal(5)
    sigma: positive ~ exponential(1)
    plate g in School {
        alpha[g] ~ normal(mu, tau)
    }
    plate i in Obs {
        observe y[i] ~ normal(alpha[school[i]], sigma)
    }
}
"""

DESIGN_NUM = """
model hier_reg[Group, K, Obs](
    X: real[Obs, K],
    group: index[Group][Obs],
    y: real[Obs]
) {
    mu: real[K] ~ normal(0, 5)
    sigma: positive ~ half_normal(2)
    plate g in Group {
        alpha[g] ~ normal(0, 2)
    }
    plate i in Obs {
        observe y[i] ~ normal(alpha[group[i]] + dot(X[i], mu), sigma)
    }
}
"""

BRADLEY_TERRY_NUM = """
model bradley_terry[Team, Match](
    home_team: index[Team][Match],
    away_team: index[Team][Match],
    y: real[Match]
) {
    sigma: positive ~ exponential(1)
    plate t in Team {
        ability[t] ~ normal(0, 2)
    }
    plate m in Match {
        observe y[m] ~ normal(ability[home_team[m]] - ability[away_team[m]], sigma)
    }
}
"""

POS_NUM = """
model pos_model[Obs](se: positive[Obs], y: real[Obs]) {
    mu ~ normal(0, 5)
    plate i in Obs {
        observe y[i] ~ normal(mu, se[i])
    }
}
"""


# ---------------------------------------------------------------------------
# Lightweight duck-typed mocks (pandas, pandas Categorical, polars, pyarrow)
# ---------------------------------------------------------------------------


class _FakeNAType:
    pass


_FakeNAType.__name__ = "NAType"
FAKE_PD_NA = _FakeNAType()


class _FakeCatAccessor:
    def __init__(self, categories: list[str], codes: list[int]) -> None:
        self.categories = categories
        self.codes = codes


class _FakePandasSeries:
    def __init__(
        self,
        values: list[Any],
        *,
        categories: list[str] | None = None,
        codes: list[int] | None = None,
    ) -> None:
        self._values = values
        if categories is not None and codes is not None:
            self.dtype = "category"
            self.cat = _FakeCatAccessor(categories, codes)
        else:
            self.dtype = "object"

    def tolist(self) -> list[Any]:
        return list(self._values)


class _FakeIloc:
    def __init__(self, series_list: list[_FakePandasSeries]) -> None:
        self._series = series_list

    def __getitem__(self, key: tuple[slice, int]) -> _FakePandasSeries:
        _, idx = key
        return self._series[idx]


class _FakePandasDF:
    def __init__(self, cols: list[tuple[str, _FakePandasSeries]]) -> None:
        self.columns = [name for name, _ in cols]
        self._series = [s for _, s in cols]
        self.dtypes = [s.dtype for s in self._series]
        self.iloc = _FakeIloc(self._series)

    def __getitem__(self, key: str) -> _FakePandasSeries:
        idx = self.columns.index(key)
        return self._series[idx]


class _FakePolarsSeries:
    def __init__(self, name: str, values: list[Any]) -> None:
        self.name = name
        self._values = values

    def to_list(self) -> list[Any]:
        return list(self._values)


class _FakePolarsDF:
    def __init__(self, cols: list[tuple[str, list[Any]]]) -> None:
        self.columns = [name for name, _ in cols]
        self._series = [_FakePolarsSeries(name, vals) for name, vals in cols]

    def get_columns(self) -> list[_FakePolarsSeries]:
        return list(self._series)

    def __getitem__(self, key: str) -> _FakePolarsSeries:
        idx = self.columns.index(key)
        return self._series[idx]


class _FakeArrowChunkedArray:
    def __init__(self, values: list[Any]) -> None:
        self._values = values

    def to_pylist(self) -> list[Any]:
        return list(self._values)


class _FakePyArrowTable:
    def __init__(self, cols: list[tuple[str, list[Any]]]) -> None:
        self.column_names = [name for name, _ in cols]
        self._cols = [_FakeArrowChunkedArray(vals) for _, vals in cols]

    def column(self, idx: int) -> _FakeArrowChunkedArray:
        return self._cols[idx]


# ---------------------------------------------------------------------------
# Real Arrow C Data Interface PyCapsule test fixture (via ctypes)
# ---------------------------------------------------------------------------

_PyCapsule_New = ctypes.pythonapi.PyCapsule_New
_PyCapsule_New.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_void_p]
_PyCapsule_New.restype = ctypes.py_object

_NOOP_SCHEMA_RELEASE = ctypes.CFUNCTYPE(None, ctypes.POINTER(_ArrowSchema))(lambda _p: None)
_NOOP_ARRAY_RELEASE = ctypes.CFUNCTYPE(None, ctypes.POINTER(_ArrowArray))(lambda _p: None)
_NOOP_STREAM_RELEASE = ctypes.CFUNCTYPE(None, ctypes.POINTER(_ArrowArrayStream))(lambda _p: None)


class _PyCapsuleTableFixture:
    """In-memory Arrow C Stream / Array provider backed by real C Arrow structs."""

    def __init__(self, col_specs: list[tuple[str, str, list[Any], list[bool] | None]]) -> None:
        # Keep ctypes buffers alive on `self` for the lifetime of the fixture.
        self._keepalive: list[Any] = []
        n_cols = len(col_specs)
        n_rows = len(col_specs[0][2]) if n_cols else 0

        child_schema_ptrs = (ctypes.POINTER(_ArrowSchema) * n_cols)()
        child_array_ptrs = (ctypes.POINTER(_ArrowArray) * n_cols)()

        for idx, (name, fmt, vals, valid) in enumerate(col_specs):
            c_schema, c_array = self._build_col(name, fmt, vals, valid)
            child_schema_ptrs[idx] = ctypes.pointer(c_schema)
            child_array_ptrs[idx] = ctypes.pointer(c_array)

        self._keepalive.extend([child_schema_ptrs, child_array_ptrs])

        self._root_schema = _ArrowSchema(
            format=b"+s",
            name=b"",
            metadata=None,
            flags=0,
            n_children=n_cols,
            children=child_schema_ptrs,
            dictionary=None,
            release=_NOOP_SCHEMA_RELEASE,
            private_data=None,
        )
        root_bufs = (ctypes.c_void_p * 1)(0)
        self._keepalive.append(root_bufs)
        self._root_array = _ArrowArray(
            length=n_rows,
            null_count=0,
            offset=0,
            n_buffers=1,
            n_children=n_cols,
            buffers=root_bufs,
            children=child_array_ptrs,
            dictionary=None,
            release=_NOOP_ARRAY_RELEASE,
            private_data=None,
        )

    def _pack_validity(self, valid: list[bool] | None) -> tuple[int, int]:
        if valid is None:
            return 0, 0
        n_bytes = (len(valid) + 7) // 8
        buf = (ctypes.c_uint8 * max(1, n_bytes))()
        nulls = 0
        for i, ok in enumerate(valid):
            if ok:
                buf[i >> 3] |= 1 << (i & 7)
            else:
                nulls += 1
        self._keepalive.append(buf)
        return ctypes.addressof(buf), nulls

    def _build_col(
        self, name: str, fmt: str, vals: list[Any], valid: list[bool] | None
    ) -> tuple[_ArrowSchema, _ArrowArray]:
        val_ptr, null_count = self._pack_validity(valid)
        name_b = name.encode("utf-8")
        fmt_b = fmt.encode("ascii")
        self._keepalive.extend([name_b, fmt_b])

        if fmt == "g":
            arr = (ctypes.c_double * len(vals))(*vals)
            bufs = (ctypes.c_void_p * 2)(val_ptr, ctypes.addressof(arr))
            self._keepalive.extend([arr, bufs])
            n_bufs = 2
        elif fmt == "l":
            arr = (ctypes.c_int64 * len(vals))(*vals)
            bufs = (ctypes.c_void_p * 2)(val_ptr, ctypes.addressof(arr))
            self._keepalive.extend([arr, bufs])
            n_bufs = 2
        elif fmt == "u":
            offsets = [0]
            blob = bytearray()
            for s in vals:
                b = (s or "").encode("utf-8")
                blob.extend(b)
                offsets.append(len(blob))
            off_arr = (ctypes.c_int32 * len(offsets))(*offsets)
            data_arr = (ctypes.c_char * max(1, len(blob))).from_buffer(
                blob if blob else bytearray(1)
            )
            bufs = (ctypes.c_void_p * 3)(
                val_ptr, ctypes.addressof(off_arr), ctypes.addressof(data_arr)
            )
            self._keepalive.extend([off_arr, data_arr, blob, bufs])
            n_bufs = 3
        elif fmt == "vu":
            # Arrow StringView: mix inline (<=12 bytes) and outline (>12 bytes) strings.
            views = bytearray(16 * len(vals))
            outline = bytearray()
            for i, s in enumerate(vals):
                b = (s or "").encode("utf-8")
                base = i * 16
                views[base : base + 4] = len(b).to_bytes(4, "little", signed=True)
                if len(b) <= 12:
                    views[base + 4 : base + 4 + len(b)] = b
                else:
                    off = len(outline)
                    outline.extend(b)
                    views[base + 4 : base + 8] = b[:4]
                    views[base + 8 : base + 12] = (0).to_bytes(4, "little", signed=True)
                    views[base + 12 : base + 16] = off.to_bytes(4, "little", signed=True)
            v_arr = (ctypes.c_char * max(1, len(views))).from_buffer(
                views if views else bytearray(1)
            )
            o_arr = (ctypes.c_char * max(1, len(outline))).from_buffer(
                outline if outline else bytearray(1)
            )
            # Arrow C Data Interface for `vu`: trailing buffer is int64[n_variadic] buffer sizes!
            sizes_arr = (ctypes.c_int64 * 1)(len(outline))
            bufs = (ctypes.c_void_p * 4)(
                val_ptr,
                ctypes.addressof(v_arr),
                ctypes.addressof(o_arr),
                ctypes.addressof(sizes_arr),
            )
            self._keepalive.extend([views, outline, v_arr, o_arr, sizes_arr, bufs])
            n_bufs = 4
        else:
            raise ValueError(f"test fixture unsupported fmt {fmt}")

        schema = _ArrowSchema(
            format=fmt_b,
            name=name_b,
            metadata=None,
            flags=0,
            n_children=0,
            children=None,
            dictionary=None,
            release=_NOOP_SCHEMA_RELEASE,
            private_data=None,
        )
        array = _ArrowArray(
            length=len(vals),
            null_count=null_count,
            offset=0,
            n_buffers=n_bufs,
            n_children=0,
            buffers=bufs,
            children=None,
            dictionary=None,
            release=_NOOP_ARRAY_RELEASE,
            private_data=None,
        )
        self._keepalive.extend([schema, array])
        return schema, array

    def __arrow_c_stream__(self, requested_schema: Any = None) -> Any:
        emitted = [False]

        def get_schema(_stream: Any, out_schema: Any) -> int:
            ctypes.memmove(out_schema, ctypes.byref(self._root_schema), ctypes.sizeof(_ArrowSchema))
            return 0

        def get_next(_stream: Any, out_array: Any) -> int:
            if not emitted[0]:
                emitted[0] = True
                ctypes.memmove(out_array, ctypes.byref(self._root_array), ctypes.sizeof(_ArrowArray))
            else:
                ctypes.memset(out_array, 0, ctypes.sizeof(_ArrowArray))
            return 0

        def get_last_error(_stream: Any) -> bytes | None:
            return None

        cb_schema = _ArrowArrayStream._fields_[0][1](get_schema)
        cb_next = _ArrowArrayStream._fields_[1][1](get_next)
        cb_err = _ArrowArrayStream._fields_[2][1](get_last_error)
        stream = _ArrowArrayStream(
            get_schema=cb_schema,
            get_next=cb_next,
            get_last_error=cb_err,
            release=_NOOP_STREAM_RELEASE,
            private_data=None,
        )
        self._keepalive.extend([cb_schema, cb_next, cb_err, stream])
        return _PyCapsule_New(ctypes.addressof(stream), b"arrow_array_stream", None)

    def __arrow_c_array__(self, requested_schema: Any = None) -> tuple[Any, Any]:
        return (
            _PyCapsule_New(ctypes.addressof(self._root_schema), b"arrow_schema", None),
            _PyCapsule_New(ctypes.addressof(self._root_array), b"arrow_array", None),
        )


class TestPythonTabularInputs(unittest.TestCase):
    def test_is_tabular_detection(self) -> None:
        self.assertFalse(is_tabular(None))
        self.assertFalse(is_tabular({"y": [1.0, 2.0]}))
        self.assertFalse(is_tabular("csv"))
        self.assertFalse(is_tabular([1, 2, 3]))
        self.assertTrue(
            is_tabular(_FakePandasDF([("y", _FakePandasSeries([1.0, 2.0]))]))
        )
        self.assertTrue(is_tabular(_FakePolarsDF([("y", [1.0, 2.0])])))
        self.assertTrue(is_tabular(_FakePyArrowTable([("y", [1.0, 2.0])])))

    def test_duck_typed_pandas_polars_pyarrow_encode_hierarchical_groups(self) -> None:
        tables = [
            _FakePandasDF(
                [
                    ("school", _FakePandasSeries(["Lincoln", "Adams", "Lincoln", "O'Brien"])),
                    ("y", _FakePandasSeries([12.5, 8.0, 14.0, -1.5])),
                ]
            ),
            _FakePolarsDF(
                [
                    ("school", ["Lincoln", "Adams", "Lincoln", "O'Brien"]),
                    ("y", [12.5, 8.0, 14.0, -1.5]),
                ]
            ),
            _FakePyArrowTable(
                [
                    ("school", ["Lincoln", "Adams", "Lincoln", "O'Brien"]),
                    ("y", [12.5, 8.0, 14.0, -1.5]),
                ]
            ),
        ]
        for tbl in tables:
            res = prepare_tabular_data(tbl, SCHOOLS_NUM)
            self.assertIsInstance(res, TabularDataResult)
            self.assertEqual(res.dims, {"Obs": 4, "School": 3})
            self.assertEqual(
                res.group_encodings["school"], ["Adams", "Lincoln", "O'Brien"]
            )
            self.assertEqual(
                res.dim_encodings["School"], ["Adams", "Lincoln", "O'Brien"]
            )
            self.assertEqual(res.data["school"], [1, 0, 1, 2])
            self.assertEqual(res.data["y"], [12.5, 8.0, 14.0, -1.5])

    def test_pandas_categorical_preserves_explicit_level_order(self) -> None:
        df = _FakePandasDF(
            [
                (
                    "school",
                    _FakePandasSeries(
                        ["Zeta", "Alpha", "Zeta"],
                        categories=["Zeta", "Alpha", "Unused"],
                        codes=[0, 1, 0],
                    ),
                ),
                ("y", _FakePandasSeries([1.0, 2.0, 3.0])),
            ]
        )
        res = prepare_tabular_data(df, SCHOOLS_NUM)
        self.assertEqual(res.dims, {"Obs": 3, "School": 3})
        self.assertEqual(res.group_encodings["school"], ["Zeta", "Alpha", "Unused"])
        self.assertEqual(res.data["school"], [0, 1, 0])

    def test_arrow_pycapsule_stream_and_array_including_string_view(self) -> None:
        # Tests Arrow C Stream (`__arrow_c_stream__`) with utf8_view (`vu`: both inline & >12B outline!)
        fixture = _PyCapsuleTableFixture(
            [
                (
                    "school",
                    "vu",
                    ["Lincoln High School", "Adams", "Lincoln High School", "O'Brien"],
                    None,
                ),
                ("y", "g", [12.5, 8.0, 14.0, -1.5], None),
            ]
        )
        res = prepare_tabular_data(fixture, SCHOOLS_NUM)
        self.assertEqual(res.dims, {"Obs": 4, "School": 3})
        self.assertEqual(
            res.group_encodings["school"],
            ["Adams", "Lincoln High School", "O'Brien"],
        )
        self.assertEqual(res.data["school"], [1, 0, 1, 2])
        self.assertEqual(res.data["y"], [12.5, 8.0, 14.0, -1.5])

        # Also test `__arrow_c_array__`-only object with validity bitmap catching a null!
        class _ArrayOnly:
            def __init__(self, inner: _PyCapsuleTableFixture) -> None:
                self._inner = inner

            def __arrow_c_array__(self, requested_schema: Any = None) -> tuple[Any, Any]:
                return self._inner.__arrow_c_array__(requested_schema)

        null_fixture = _ArrayOnly(
            _PyCapsuleTableFixture(
                [
                    ("school", "u", ["Adams", "Lincoln"], [True, True]),
                    ("y", "g", [1.0, 0.0], [True, False]),
                ]
            )
        )
        with self.assertRaisesRegex(ValueError, r"row 2.*`y`"):
            prepare_tabular_data(null_fixture, SCHOOLS_NUM)

    def test_strictly_rejects_contrast_coding_for_real_positive_and_design_matrix(
        self,
    ) -> None:
        lin_num = """
model lin[Obs](x: real[Obs], y: real[Obs]) {
    b ~ normal(0, 2)
    plate i in Obs { observe y[i] ~ normal(b * x[i], 1) }
}
"""
        df_str = _FakePolarsDF([("x", ["control", "treatment"]), ("y", [1.0, 2.5])])
        with self.assertRaisesRegex(ValueError, r"`x`.*contrast coding"):
            prepare_tabular_data(df_str, lin_num)

        df_cat = _FakePandasDF(
            [
                (
                    "x",
                    _FakePandasSeries(
                        ["control", "treatment"],
                        categories=["control", "treatment"],
                        codes=[0, 1],
                    ),
                ),
                ("y", _FakePandasSeries([1.0, 2.5])),
            ]
        )
        with self.assertRaisesRegex(ValueError, r"`x`.*contrast coding"):
            prepare_tabular_data(df_cat, lin_num)

        df_design = _FakePolarsDF(
            [
                ("X[0]", [1.0, 1.0]),
                ("X[1]", ["urban", "rural"]),
                ("group", ["North", "South"]),
                ("y", [2.1, 3.4]),
            ]
        )
        with self.assertRaisesRegex(ValueError, r"`X\[1\]`.*contrast coding"):
            prepare_tabular_data(df_design, DESIGN_NUM)

    def test_rejects_missing_nan_empty_duplicates_mixed_and_support_violations(
        self,
    ) -> None:
        # Missing None / pd.NA / NaN / Inf
        for bad_y in ([1.0, None], [1.0, FAKE_PD_NA], [1.0, float("nan")], [1.0, float("inf")]):
            df = _FakePolarsDF([("school", ["A", "B"]), ("y", bad_y)])
            with self.assertRaisesRegex(ValueError, r"row 2.*`y`"):
                prepare_tabular_data(df, SCHOOLS_NUM)

        # Missing categorical code (-1 in pandas)
        df_cat_na = _FakePandasDF(
            [
                (
                    "school",
                    _FakePandasSeries(
                        ["A", None], categories=["A", "B"], codes=[0, -1]
                    ),
                ),
                ("y", _FakePandasSeries([1.0, 2.0])),
            ]
        )
        with self.assertRaisesRegex(ValueError, r"row 2.*`school`"):
            prepare_tabular_data(df_cat_na, SCHOOLS_NUM)

        # Empty table (0 cols / 0 rows)
        with self.assertRaisesRegex(ValueError, r"0 columns"):
            prepare_tabular_data(_FakePolarsDF([]), SCHOOLS_NUM)
        with self.assertRaisesRegex(ValueError, r"0 data rows"):
            prepare_tabular_data(_FakePolarsDF([("school", []), ("y", [])]), SCHOOLS_NUM)

        # Duplicate column names
        dup_df = _FakePandasDF(
            [
                ("y", _FakePandasSeries([1.0, 2.0])),
                ("y", _FakePandasSeries([3.0, 4.0])),
            ]
        )
        with self.assertRaisesRegex(ValueError, r"duplicate column.*`y`"):
            prepare_tabular_data(dup_df, SCHOOLS_NUM)

        # Mixed string + numeric column
        mixed_df = _FakePolarsDF([("school", ["A", 1]), ("y", [1.0, 2.0])])
        with self.assertRaisesRegex(TypeError, r"mixed string"):
            prepare_tabular_data(mixed_df, SCHOOLS_NUM)

        # Unsupported complex/dict column
        unsup_df = _FakePolarsDF([("school", ["A", "B"]), ("y", [{"a": 1}, {"a": 2}])])
        with self.assertRaisesRegex(TypeError, r"unsupported value type"):
            prepare_tabular_data(unsup_df, SCHOOLS_NUM)

        # Support violation for positive[Obs]
        pos_df = _FakePolarsDF([("se", [0.5, 0.0]), ("y", [1.0, 2.0])])
        with self.assertRaisesRegex(ValueError, r"row 2.*`se`.*positive"):
            prepare_tabular_data(pos_df, POS_NUM)

    def test_shared_codomain_dictionary_and_mixed_int_str_rejection(self) -> None:
        df = _FakePolarsDF(
            [
                ("home_team", ["A", "B"]),
                ("away_team", ["B", "C"]),
                ("y", [1.2, -0.5]),
            ]
        )
        res = prepare_tabular_data(df, BRADLEY_TERRY_NUM)
        self.assertEqual(res.dims, {"Match": 2, "Team": 3})
        self.assertEqual(res.dim_encodings["Team"], ["A", "B", "C"])
        self.assertEqual(res.data["home_team"], [0, 1])
        self.assertEqual(res.data["away_team"], [1, 2])

        mixed = _FakePolarsDF(
            [("home_team", [0, 1]), ("away_team", ["B", "C"]), ("y", [1.2, -0.5])]
        )
        with self.assertRaisesRegex(ValueError, r"cannot mix raw integer IDs"):
            prepare_tabular_data(mixed, BRADLEY_TERRY_NUM)

    @mock.patch.object(ppl, "_native_module", lambda: None)
    def test_model_builder_sample_and_predict_with_tabular_data(self) -> None:
        with model("schools") as m:
            School = m.dim_set("School")
            Obs = m.dim_set("Obs")
            school = m.data("school", Index(School)[Obs])
            y = m.data("y", Real[Obs])
            mu = m.rv("mu", Normal(0, 5))
            tau = m.rv("tau", Normal(0, 5), support=Positive)
            sigma = m.rv("sigma", Normal(0, 2), support=Positive)
            with m.plate("g", School) as g:
                alpha = m.rv("alpha", Normal(mu, tau), index=g)
            with m.plate("i", Obs) as i:
                m.observe(y[i], Normal(alpha[school[i]], sigma))

        df = _FakePolarsDF(
            [
                ("school", ["Lincoln", "Adams", "Lincoln"]),
                ("y", [12.5, 8.0, 14.0]),
            ]
        )
        captured_data: list[dict[str, Any]] = []

        def fake_cli(args: list[str], **_: object) -> str:
            cmd = args[0]
            if cmd == "sample":
                data_path = Path(args[args.index("--data") + 1])
                captured_data.append(json.loads(data_path.read_text(encoding="utf-8")))
                fit_path = Path(args[args.index("--save-fit") + 1])
                fit_path.write_text(
                    json.dumps(
                        {
                            "schema_version": "numfit/v1",
                            "model_name": "schools",
                            "model_hash": "deadbeef",
                            "num_source": m.export_num(),
                            "dim_sizes": {"School": 2, "Obs": 3},
                            "orig_dim": 5,
                            "reduced_dim": 3,
                            "explain_text": "",
                            "certificates_verified": 1,
                            "param_names": ["mu"],
                            "draws": [[10.0], [11.0]],
                            "summaries": [],
                            "divergences": 0,
                            "chains": 1,
                            "warmup": 0,
                            "draws_per_chain": 2,
                        }
                    ),
                    encoding="utf-8",
                )
                return "ok"
            if cmd == "predict":
                nd_path = Path(args[args.index("--newdata") + 1])
                captured_data.append(json.loads(nd_path.read_text(encoding="utf-8")))
                return json.dumps({"kind": "predict", "summaries": [], "draws": []})
            raise AssertionError(f"unexpected cmd {cmd}")

        with mock.patch.object(ppl, "_run_cli", fake_cli):
            fit = m.sample(df, chains=1, warmup=10, draws=2)
            self.assertEqual(fit.group_encodings, {"school": ["Adams", "Lincoln"]})
            self.assertEqual(fit.dim_encodings, {"School": ["Adams", "Lincoln"]})
            self.assertEqual(captured_data[0]["school"], [1, 0, 1])
            self.assertEqual(captured_data[0]["dims"], {"Obs": 3, "School": 2})

            # Predict on new tabular data with 1 seen group ("Lincoln" -> 1) and 1 unseen ("Zeta" -> 2)
            new_df = _FakePolarsDF([("school", ["Lincoln", "Zeta"])])
            fit.predict(new_df)
            self.assertEqual(captured_data[1]["school"], [1, 2])
            self.assertEqual(captured_data[1]["dims"], {"Obs": 2, "School": 3})

    def test_real_pandas_polars_pyarrow_if_installed(self) -> None:
        # Automatically exercises live pandas / polars / pyarrow when installed in CI.
        try:
            import pandas as pd  # type: ignore[import-not-found]
        except ImportError:
            pd = None

        if pd is not None:
            pdf = pd.DataFrame(
                {
                    "school": pd.Categorical(
                        ["Lincoln", "Adams", "Lincoln"],
                        categories=["Lincoln", "Adams"],
                    ),
                    "y": [12.5, 8.0, 14.0],
                }
            )
            res = prepare_tabular_data(pdf, SCHOOLS_NUM)
            self.assertEqual(res.group_encodings["school"], ["Lincoln", "Adams"])
            self.assertEqual(res.data["school"], [0, 1, 0])

        try:
            import polars as pl  # type: ignore[import-not-found]
        except ImportError:
            pl = None

        if pl is not None:
            pldf = pl.DataFrame({"school": ["Lincoln", "Adams", "Lincoln"], "y": [12.5, 8.0, 14.0]})
            res = prepare_tabular_data(pldf, SCHOOLS_NUM)
            self.assertEqual(res.group_encodings["school"], ["Adams", "Lincoln"])
            self.assertEqual(res.data["school"], [1, 0, 1])

        try:
            import pyarrow as pa  # type: ignore[import-not-found]
        except ImportError:
            pa = None

        if pa is not None:
            pat = pa.table({"school": ["Lincoln", "Adams", "Lincoln"], "y": [12.5, 8.0, 14.0]})
            res = prepare_tabular_data(pat, SCHOOLS_NUM)
            self.assertEqual(res.group_encodings["school"], ["Adams", "Lincoln"])
            self.assertEqual(res.data["school"], [1, 0, 1])

            # Live PyArrow struct slice + parent struct validity mask regression (P1 #3)
            struct_arr = pa.StructArray.from_arrays(
                [pa.array(["Adams", "Lincoln", "Zeta"]), pa.array([11.0, 22.0, 33.0])],
                names=["school", "y"],
            )
            sliced = struct_arr.slice(1, 1)
            res_slice = prepare_tabular_data(sliced, SCHOOLS_NUM)
            self.assertEqual(res_slice.data["y"], [22.0])
            self.assertEqual(res_slice.group_encodings["school"], ["Lincoln"])

            masked = pa.StructArray.from_arrays(
                [pa.array(["Adams", "Lincoln", "Zeta"]), pa.array([11.0, 22.0, 33.0])],
                names=["school", "y"],
                mask=pa.array([False, True, False]),
            )
            with self.assertRaisesRegex(ValueError, r"row 2"):
                prepare_tabular_data(masked, SCHOOLS_NUM)

    def test_arrow_parent_struct_slice_and_validity_mask_regression(self) -> None:
        # P1 #3: parent struct offset/length slicing MUST compose with child arrays.
        fixture = _PyCapsuleTableFixture(
            [
                ("school", "u", ["Adams", "Lincoln", "Zeta"], None),
                ("y", "g", [11.0, 22.0, 33.0], None),
            ]
        )
        # Slice parent struct to offset=1, length=1 -> must read ONLY row index 1 ("Lincoln", 22.0)!
        fixture._root_array.offset = 1
        fixture._root_array.length = 1
        res = prepare_tabular_data(fixture, SCHOOLS_NUM)
        self.assertEqual(res.n_rows, 1)
        self.assertEqual(res.group_encodings["school"], ["Lincoln"])
        self.assertEqual(res.data["y"], [22.0])

        # P1 #3: parent struct validity bitmap [True, False, True] MUST mask child row 2 as missing!
        masked_fixture = _PyCapsuleTableFixture(
            [
                ("school", "u", ["Adams", "Lincoln", "Zeta"], None),
                ("y", "g", [11.0, 22.0, 33.0], None),
            ]
        )
        parent_val_ptr, parent_nulls = masked_fixture._pack_validity([True, False, True])
        parent_bufs = (ctypes.c_void_p * 1)(parent_val_ptr)
        masked_fixture._keepalive.append(parent_bufs)
        masked_fixture._root_array.buffers = parent_bufs
        masked_fixture._root_array.null_count = parent_nulls
        with self.assertRaisesRegex(ValueError, r"row 2"):
            prepare_tabular_data(masked_fixture, SCHOOLS_NUM)

    def test_arrow_malformed_buffers_and_bounds_raise_value_error(self) -> None:
        # P1 #4: unchecked buffer counts, null pointers, short child lengths, and out-of-bounds views
        # must raise crisp ValueError BEFORE any ctypes memory dereference!
        from numenomics.tabular import _extract_via_arrow_pycapsule

        # 1. null_count > 0 with null validity buffer pointer
        f1 = _PyCapsuleTableFixture([("school", "u", ["A"], None), ("y", "g", [1.0], None)])
        f1._root_array.children[1].contents.null_count = 1
        with self.assertRaisesRegex(ValueError, r"null_count=1 with null validity buffer"):
            _extract_via_arrow_pycapsule(f1)

        # 2. Missing required buffer count (n_buffers < 2)
        f2 = _PyCapsuleTableFixture([("school", "u", ["A"], None), ("y", "g", [1.0], None)])
        f2._root_array.children[1].contents.n_buffers = 1
        with self.assertRaisesRegex(ValueError, r"expected at least 2 buffer"):
            _extract_via_arrow_pycapsule(f2)

        # 3. Null data pointer for non-empty column (float AND bool `b`!)
        f3 = _PyCapsuleTableFixture([("school", "u", ["A"], None), ("y", "g", [1.0], None)])
        zero_bufs = (ctypes.c_void_p * 2)(0, 0)
        f3._keepalive.append(zero_bufs)
        f3._root_array.children[1].contents.buffers = zero_bufs
        with self.assertRaisesRegex(ValueError, r"null data buffer"):
            _extract_via_arrow_pycapsule(f3)

        # 3b. Null data pointer for boolean (`b`) column must raise ValueError (NEVER decode as True!)
        f3b = _PyCapsuleTableFixture([("school", "u", ["A"], None), ("flag", "g", [1.0], None)])
        bool_fmt = b"b"
        zero_bool_bufs = (ctypes.c_void_p * 2)(0, 0)
        f3b._keepalive.extend([bool_fmt, zero_bool_bufs])
        f3b._root_schema.children[1].contents.format = bool_fmt
        f3b._root_array.children[1].contents.buffers = zero_bool_bufs
        with self.assertRaisesRegex(ValueError, r"null data buffer"):
            _extract_via_arrow_pycapsule(f3b)

        # 4. Child length shorter than parent slice [offset, offset + length)
        f4 = _PyCapsuleTableFixture(
            [("school", "u", ["A", "B"], None), ("y", "g", [1.0, 2.0], None)]
        )
        f4._root_array.offset = 1
        f4._root_array.length = 2
        with self.assertRaisesRegex(ValueError, r"too short for parent slice"):
            _extract_via_arrow_pycapsule(f4)

        # 5. Out-of-bounds utf8_view variadic buffer index / byte range
        f5 = _PyCapsuleTableFixture(
            [("school", "vu", ["Long School Name Over 12 Bytes"], None), ("y", "g", [1.0], None)]
        )
        # Shrink variadic buffer size metadata to 4 bytes -> byte range [0, 30) exceeds 4!
        tiny_sizes = (ctypes.c_int64 * 1)(4)
        f5._keepalive.append(tiny_sizes)
        f5._root_array.children[0].contents.buffers[3] = ctypes.addressof(tiny_sizes)
        with self.assertRaisesRegex(ValueError, r"exceeds variadic buffer 0 size 4"):
            _extract_via_arrow_pycapsule(f5)

    def test_save_load_predict_preserves_training_group_encodings_and_fails_closed(
        self,
    ) -> None:
        # P1 #2: Live save -> load -> predict round-trip verifying single-row "B" predicts +5, not -5!
        import tempfile

        df = _FakePolarsDF(
            [
                ("school", ["A", "A", "A", "A", "B", "B", "B", "B"]),
                ("y", [-5.1, -4.9, -5.0, -5.05, 5.1, 4.9, 5.0, 5.05]),
            ]
        )
        with tempfile.TemporaryDirectory() as tmp:
            fit_path = Path(tmp) / "schools.numfit"
            fit = numenomics.sample_num(
                SCHOOLS_NUM, df, chains=2, warmup=50, draws=50, seed=42
            )
            self.assertEqual(fit.dim_encodings, {"School": ["A", "B"]})
            fit.save(fit_path)

            reloaded = numenomics.NumFit.load(fit_path)
            self.assertEqual(reloaded.dim_encodings, {"School": ["A", "B"]})
            self.assertEqual(reloaded.group_encodings, {"school": ["A", "B"]})

            pred_b = reloaded.posterior_epred(_FakePolarsDF([("school", ["B"])]), seed=7)
            self.assertGreater(pred_b["summaries"][0]["mean"], 2.0)

            pred_a = reloaded.posterior_epred(_FakePolarsDF([("school", ["A"])]), seed=7)
            self.assertLess(pred_a["summaries"][0]["mean"], -2.0)

            with self.assertRaises(Exception):
                reloaded.predict(
                    _FakePolarsDF([("school", ["C"])]),
                    allow_new_levels=False,
                    seed=7,
                )

            # Fail closed when predicting categorical strings against a fit trained from raw dict (no dim_encodings)
            raw_fit = numenomics.sample_num(
                SCHOOLS_NUM,
                {"dims": {"School": 2, "Obs": 4}, "school": [0, 0, 1, 1], "y": [-5.0, -4.9, 5.0, 5.1]},
                chains=1,
                warmup=20,
                draws=20,
                seed=11,
            )
            with self.assertRaisesRegex(ValueError, r"training group dictionary"):
                raw_fit.predict(_FakePolarsDF([("school", ["B"])]), seed=7)

    def test_typed_int_column_uses_known_training_dictionary(self) -> None:
        # B2: Training on ["1", "A"] ("1" -> ID 0, "A" -> ID 1) then predicting on an
        # integer-typed column [1] MUST map 1 -> "1" (ID 0, mean ~ -5), NOT ID 1 (+5)!
        train_df = _FakePolarsDF(
            [
                ("school", ["1", "1", "1", "1", "A", "A", "A", "A"]),
                ("y", [-5.1, -4.9, -5.0, -5.05, 5.1, 4.9, 5.0, 5.05]),
            ]
        )
        fit = numenomics.sample_num(
            SCHOOLS_NUM, train_df, chains=2, warmup=50, draws=50, seed=42
        )
        self.assertEqual(fit.dim_encodings, {"School": ["1", "A"]})

        # Pure-Python binding check on typed integer column [1] -> ID 0
        pred_int_df = _FakePolarsDF([("school", [1])])
        bound = prepare_tabular_data(
            pred_int_df,
            SCHOOLS_NUM,
            known_dim_encodings=fit.dim_encodings,
            for_predict=True,
        )
        self.assertEqual(bound.data["school"], [0])
        self.assertEqual(bound.dims["School"], 2)

        # End-to-end prediction on typed integer [1] -> mean < -2.0 (group "1", NOT "A"!)
        pred_one = fit.posterior_epred(pred_int_df, seed=7)
        self.assertLess(pred_one["summaries"][0]["mean"], -2.0)

        # Unseen integer [99] MUST be treated as unseen label "99" and rejected when allow_new_levels=False
        with self.assertRaises(Exception):
            fit.predict(
                _FakePolarsDF([("school", [99])]), allow_new_levels=False, seed=7
            )

        # Non-integer float [1.5] MUST still be rejected cleanly!
        with self.assertRaisesRegex(ValueError, r"non-integer float"):
            prepare_tabular_data(
                _FakePolarsDF([("school", [1.5])]),
                SCHOOLS_NUM,
                known_dim_encodings=fit.dim_encodings,
                for_predict=True,
            )

    def test_tabular_data_result_in_predict_cannot_bypass_fit_dim_encodings(
        self,
    ) -> None:
        # B3: Passing an independently prepared TabularDataResult into predict/posterior_epred
        # MUST NOT silently bypass fit.dim_encodings (which would map ["B"] to ID 0 = "A")!
        train_df = _FakePolarsDF(
            [
                ("school", ["A", "A", "A", "A", "B", "B", "B", "B"]),
                ("y", [-5.1, -4.9, -5.0, -5.05, 5.1, 4.9, 5.0, 5.05]),
            ]
        )
        fit = numenomics.sample_num(
            SCHOOLS_NUM, train_df, chains=2, warmup=50, draws=50, seed=42
        )
        df_b = _FakePolarsDF([("school", ["B"]), ("y", [0.0])])
        wrong_prep = prepare_tabular_data(df_b, SCHOOLS_NUM)
        self.assertEqual(wrong_prep.dim_encodings, {"School": ["B"]})

        with self.assertRaisesRegex(ValueError, r"incompatible or missing group encoding"):
            fit.posterior_epred(wrong_prep, seed=7)

        # Properly prepared with fit.dim_encodings succeeds and predicts group B (> +2.0)!
        good_prep = prepare_tabular_data(
            _FakePolarsDF([("school", ["B"])]),
            SCHOOLS_NUM,
            known_dim_encodings=fit.dim_encodings,
            for_predict=True,
        )
        pred_b = fit.posterior_epred(good_prep, seed=7)
        self.assertGreater(pred_b["summaries"][0]["mean"], 2.0)

        # Passing a categorically encoded TabularDataResult into a fit with no dim_encodings fails closed!
        raw_fit = numenomics.sample_num(
            SCHOOLS_NUM,
            {"dims": {"School": 2, "Obs": 4}, "school": [0, 0, 1, 1], "y": [-5.0, -4.9, 5.0, 5.1]},
            chains=1,
            warmup=20,
            draws=20,
            seed=11,
        )
        with self.assertRaisesRegex(ValueError, r"no persisted training group dictionary"):
            raw_fit.posterior_epred(wrong_prep, seed=7)

        # Mixed-dimension B3 bypass guard: fit with categorical G + integer-indexed H MUST
        # reject a pre-built TabularDataResult with matching G + extra categorical H!
        mixed_num = """
model mixed_gh[G, H, Obs](
    g: index[G][Obs],
    h: index[H][Obs],
    y: real[Obs]
) {
    sigma: positive ~ exponential(1)
    plate gi in G {
        a[gi] ~ normal(0, 5)
    }
    plate hi in H {
        b[hi] ~ normal(0, 5)
    }
    plate i in Obs {
        observe y[i] ~ normal(a[g[i]] + b[h[i]], sigma)
    }
}
"""
        mixed_train = _FakePolarsDF(
            [
                ("g", ["A", "A", "B", "B"]),
                ("h", [0, 1, 0, 1]),
                ("y", [-5.0, -3.0, 3.0, 5.0]),
            ]
        )
        mixed_fit = numenomics.sample_num(
            mixed_num, mixed_train, chains=1, warmup=20, draws=20, seed=13
        )
        self.assertEqual(mixed_fit.dim_encodings, {"G": ["A", "B"]})

        # Independently prepared result matches G=["A", "B"] but adds extra categorical H=["Y"]!
        mixed_bad_prep = prepare_tabular_data(
            _FakePolarsDF(
                [
                    ("g", ["A", "B"]),
                    ("h", ["Y", "Y"]),
                    ("y", [0.0, 0.0]),
                ]
            ),
            mixed_num,
        )
        self.assertEqual(mixed_bad_prep.dim_encodings, {"G": ["A", "B"], "H": ["Y"]})
        with self.assertRaisesRegex(ValueError, r"\['H'\].*no persisted training group dictionary"):
            mixed_fit.posterior_epred(mixed_bad_prep, seed=7)

    def test_bounded_interval_type_and_native_predict_hook(self) -> None:
        # N1: Nested parentheses in `interval(0, 1)[Obs]` must parse cleanly in pure-Python fallback,
        # and native `ppl_bind_tabular_predict` must be invoked when available.
        from unittest import mock
        from numenomics import tabular as tabular_mod

        bounded_num = """
model bounded[Obs](p: interval(0, 1)[Obs], y: real[Obs]) {
    a ~ normal(0, 2)
    b ~ normal(0, 2)
    sigma: positive ~ exponential(1)
    plate i in Obs {
        observe y[i] ~ normal(a + b * p[i], sigma)
    }
}
"""
        ok_df = _FakePolarsDF([("p", [0.2, 0.8]), ("y", [1.0, 2.0])])
        res = prepare_tabular_data(ok_df, bounded_num)
        self.assertEqual(res.dims, {"Obs": 2})
        self.assertEqual(res.data["p"], [0.2, 0.8])

        bad_df = _FakePolarsDF([("p", [0.2, 1.0]), ("y", [1.0, 2.0])])
        with self.assertRaisesRegex(ValueError, r"violates (support|upper bound|lower bound)"):
            prepare_tabular_data(bad_df, bounded_num)

        # Verify native `ppl_bind_tabular_predict` is called when `for_predict=True` and `fit_json` is passed.
        called: list[tuple[Any, ...]] = []

        class _FakeNative:
            def ppl_bind_tabular_predict(
                self, fit_json: str, payload_json: str, col_map_json: Any, known_json: Any
            ) -> str:
                called.append((fit_json, payload_json, col_map_json, known_json))
                return json.dumps(
                    {
                        "newdata_json": json.dumps({"dims": {"Obs": 2}, "p": [0.2, 0.8]}),
                        "dims": {"Obs": 2},
                        "group_encodings": {},
                        "dim_encodings": {},
                        "warnings": [],
                        "n_rows": 2,
                        "columns": ["p"],
                    }
                )

        pred_df = _FakePolarsDF([("p", [0.2, 0.8])])
        with mock.patch.object(tabular_mod, "_try_native_module", return_value=_FakeNative()):
            pred_res = prepare_tabular_data(
                pred_df,
                bounded_num,
                for_predict=True,
                fit_json='{"schema_version":"numfit/v1"}',
            )
        self.assertEqual(len(called), 1)
        self.assertEqual(pred_res.data["p"], [0.2, 0.8])

    def test_loo_and_priorsense_preserve_non_lexicographic_dim_encodings_and_reject_unseen(
        self,
    ) -> None:
        from numenomics import ppl as ppl_mod
        from numenomics import tabular as tabular_mod

        fit = ppl_mod.NumFit(
            {
                "schema_version": "numfit/v1",
                "model_name": "schools",
                "model_hash": "deadbeef" * 8,
                "num_source": SCHOOLS_NUM,
                "orig_dim": 5,
                "reduced_dim": 3,
                "n_chains": 1,
                "n_warmup": 10,
                "n_draws": 1,
                "param_names": ["mu", "tau", "sigma", "alpha[0]", "alpha[1]"],
                "draws": [[0.0, 1.0, 1.0, -5.0, 5.0]],
                "summaries": [],
                "diagnostics": {},
                "explain_text": "",
                "certificates_verified": 1,
                "dim_encodings": {"School": ["B", "A"]},
                "group_encodings": {"school": ["B", "A"]},
            }
        )

        # Plain string column `["A", "B", "A"]` would sort lexicographically to `A=0, B=1`
        # if `fit.dim_encodings` (`["B", "A"]`) were dropped; must encode as `[1, 0, 1]`.
        plain_df = _FakePolarsDF([("school", ["A", "B", "A"]), ("y", [5.0, -5.0, 4.9])])
        seen_loo: list[dict[str, Any]] = []
        seen_ps: list[tuple[dict[str, Any], float]] = []

        class _FakeNativeLoo:
            def ppl_loo(self, _fit_json: str, data_json: str) -> str:
                seen_loo.append(json.loads(data_json))
                return json.dumps({"elpd_loo": -1.5, "n_obs": 3})

            def ppl_priorsense(self, _fit_json: str, data_json: str, alpha: float) -> str:
                seen_ps.append((json.loads(data_json), alpha))
                return json.dumps({"diagnosis": "no_conflict"})

        with (
            mock.patch.object(tabular_mod, "_try_native_module", return_value=None),
            mock.patch.object(ppl_mod, "_native_module", return_value=_FakeNativeLoo()),
        ):
            fit.loo(plain_df)
            fit.priorsense(plain_df, alpha=1.1)

        self.assertEqual(len(seen_loo), 1)
        self.assertEqual(seen_loo[0]["school"], [1, 0, 1])
        self.assertEqual(seen_loo[0]["dims"], {"School": 2, "Obs": 3})
        self.assertEqual(len(seen_ps), 1)
        self.assertEqual(seen_ps[0][0]["school"], [1, 0, 1])
        self.assertEqual(seen_ps[0][1], 1.1)

        # Unseen level "C" MUST be rejected by both `loo()` and `priorsense()`.
        unseen_df = _FakePolarsDF([("school", ["A", "C"]), ("y", [5.0, 0.0])])
        with (
            mock.patch.object(tabular_mod, "_try_native_module", return_value=None),
            mock.patch.object(ppl_mod, "_native_module", return_value=_FakeNativeLoo()),
        ):
            with self.assertRaisesRegex(ValueError, r"unseen level.*'C'"):
                fit.loo(unseen_df)
            with self.assertRaisesRegex(ValueError, r"unseen level.*'C'"):
                fit.priorsense(unseen_df)


if __name__ == "__main__":
    unittest.main()

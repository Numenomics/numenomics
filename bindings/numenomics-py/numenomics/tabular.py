"""Tabular DataFrame inputs for Numenomics Python bindings (zero hard dependencies).

Accepts ``pandas.DataFrame``, ``polars.DataFrame``, ``pyarrow.Table``,
``pyarrow.RecordBatch``, any Arrow PyCapsule stream/array provider
(``__arrow_c_stream__`` / ``__arrow_c_array__``), and duck-typed column-table
objects directly as ``data`` (or ``newdata``) inputs without requiring ``pandas``,
``polars``, or ``pyarrow`` to be installed.

Strict statistical contract (matching ``numenomics-lower::tabular`` and WASM):
- **Hierarchical group IDs ONLY:** Categorical / string columns are auto-encoded
  *strictly* when bound to ``index[Group][Obs]`` declarations, mapping unique labels
  deterministically to 0-based ``.num`` indices ``0..G-1`` and exposing exact
  ``group_encodings`` and ``dim_encodings`` metadata.
- **NEVER contrast coding:** Categorical / string columns bound to ``real[...]``,
  ``positive[...]``, ``int[...]``, ``bool[...]``, or 2D design matrices
  ``real[Obs, K]`` are strictly rejected with an actionable error.
- **Strict data hygiene:** Empty tables, duplicate/empty column names, missing
  values (``None``, ``NaN``, ``pd.NA``, ``Inf``), and mixed/unsupported column
  types raise crisp ``ValueError`` / ``TypeError`` diagnostics.
- **Arrow C Data Interface trust model:** ``__arrow_c_stream__`` and
  ``__arrow_c_array__`` expose native C pointers (``ArrowSchema*``,
  ``ArrowArray*``, ``ArrowArrayStream*``) and therefore require trusted Arrow
  producers (such as PyArrow, Polars, DuckDB, or nanoarrow). Before any
  ``ctypes`` memory dereference, this reader validates all structural invariants
  (non-negative lengths/offsets, parent/child slice coverage, parent & child
  validity bitmaps, required buffer counts, non-null data/offsets/sizes
  pointers, dictionary code bounds, and ``utf8_view`` variadic buffer bounds).
"""

from __future__ import annotations

import ctypes
import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

TABULAR_WIRE_KEY = "__numenomics_tabular__"


@dataclass
class TabularDataResult:
    """Bound `.num` data dictionary and group-encoding metadata extracted from a table."""

    data: dict[str, Any]
    dims: dict[str, int]
    group_encodings: dict[str, list[str]] = field(default_factory=dict)
    dim_encodings: dict[str, list[str]] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    n_rows: int = 0
    columns: list[str] = field(default_factory=list)

    @property
    def data_json(self) -> str:
        return json.dumps(self.data)


# ============================================================================
# Duck-Typed Tabular Detection
# ============================================================================


def is_tabular(obj: Any) -> bool:
    """Return True if ``obj`` is a supported tabular DataFrame / Arrow table."""
    if obj is None or isinstance(
        obj, (dict, str, bytes, bytearray, list, tuple, set, frozenset, int, float, bool, Path)
    ):
        return False
    if isinstance(obj, TabularDataResult):
        return False
    if hasattr(obj, "__arrow_c_stream__") or hasattr(obj, "__arrow_c_array__"):
        return True
    if hasattr(obj, "column_names") and callable(getattr(obj, "column", None)):
        return True
    cols = getattr(obj, "columns", None)
    if cols is not None and not callable(cols) and hasattr(obj, "__getitem__"):
        return True
    if hasattr(obj, "__dataframe__"):
        return True
    return False


# ============================================================================
# Arrow C Data Interface (PyCapsule) Reader via Pure Stdlib ctypes
# ============================================================================


class _ArrowSchema(ctypes.Structure):
    pass


_ArrowSchema._fields_ = [
    ("format", ctypes.c_char_p),
    ("name", ctypes.c_char_p),
    ("metadata", ctypes.c_char_p),
    ("flags", ctypes.c_int64),
    ("n_children", ctypes.c_int64),
    ("children", ctypes.POINTER(ctypes.POINTER(_ArrowSchema))),
    ("dictionary", ctypes.POINTER(_ArrowSchema)),
    ("release", ctypes.CFUNCTYPE(None, ctypes.POINTER(_ArrowSchema))),
    ("private_data", ctypes.c_void_p),
]


class _ArrowArray(ctypes.Structure):
    pass


_ArrowArray._fields_ = [
    ("length", ctypes.c_int64),
    ("null_count", ctypes.c_int64),
    ("offset", ctypes.c_int64),
    ("n_buffers", ctypes.c_int64),
    ("n_children", ctypes.c_int64),
    ("buffers", ctypes.POINTER(ctypes.c_void_p)),
    ("children", ctypes.POINTER(ctypes.POINTER(_ArrowArray))),
    ("dictionary", ctypes.POINTER(_ArrowArray)),
    ("release", ctypes.CFUNCTYPE(None, ctypes.POINTER(_ArrowArray))),
    ("private_data", ctypes.c_void_p),
]


class _ArrowArrayStream(ctypes.Structure):
    pass


_ArrowArrayStream._fields_ = [
    (
        "get_schema",
        ctypes.CFUNCTYPE(
            ctypes.c_int,
            ctypes.POINTER(_ArrowArrayStream),
            ctypes.POINTER(_ArrowSchema),
        ),
    ),
    (
        "get_next",
        ctypes.CFUNCTYPE(
            ctypes.c_int,
            ctypes.POINTER(_ArrowArrayStream),
            ctypes.POINTER(_ArrowArray),
        ),
    ),
    (
        "get_last_error",
        ctypes.CFUNCTYPE(ctypes.c_char_p, ctypes.POINTER(_ArrowArrayStream)),
    ),
    ("release", ctypes.CFUNCTYPE(None, ctypes.POINTER(_ArrowArrayStream))),
    ("private_data", ctypes.c_void_p),
]

_PyCapsule_GetPointer = ctypes.pythonapi.PyCapsule_GetPointer
_PyCapsule_GetPointer.argtypes = [ctypes.py_object, ctypes.c_char_p]
_PyCapsule_GetPointer.restype = ctypes.c_void_p

_ARROW_INT_CTYPES: dict[str, Any] = {
    "c": ctypes.c_int8,
    "C": ctypes.c_uint8,
    "s": ctypes.c_int16,
    "S": ctypes.c_uint16,
    "i": ctypes.c_int32,
    "I": ctypes.c_uint32,
    "l": ctypes.c_int64,
    "L": ctypes.c_uint64,
}

_ARROW_FLOAT_CTYPES: dict[str, Any] = {
    "f": ctypes.c_float,
    "g": ctypes.c_double,
}


def _arrow_bit_is_set(bitmap_ptr: int, bit_idx: int) -> bool:
    if not bitmap_ptr:
        return True
    byte_val = ctypes.c_uint8.from_address(bitmap_ptr + (bit_idx >> 3)).value
    return bool((byte_val >> (bit_idx & 7)) & 1)


def _validate_arrow_array_header(
    col_name: str,
    array: _ArrowArray,
    *,
    required_buffers: int,
    parent_offset: int,
    parent_length: int | None,
) -> tuple[int, int, int]:
    """Validate ArrowArray structural invariants before any pointer dereference.

    Returns ``(eff_offset, eff_length, validity_ptr)``.
    """
    arr_len = int(array.length)
    arr_off = int(array.offset)
    n_bufs = int(array.n_buffers)
    null_count = int(array.null_count)

    if arr_len < 0:
        raise ValueError(f"malformed Arrow column `{col_name}`: negative length {arr_len}")
    if arr_off < 0:
        raise ValueError(f"malformed Arrow column `{col_name}`: negative offset {arr_off}")
    if n_bufs < 0:
        raise ValueError(f"malformed Arrow column `{col_name}`: negative n_buffers {n_bufs}")
    if null_count < -1:
        raise ValueError(
            f"malformed Arrow column `{col_name}`: invalid null_count {null_count}"
        )
    if parent_offset < 0:
        raise ValueError(
            f"malformed Arrow column `{col_name}`: negative parent offset {parent_offset}"
        )

    if parent_length is not None:
        if parent_length < 0:
            raise ValueError(
                f"malformed Arrow column `{col_name}`: negative parent length {parent_length}"
            )
        if parent_offset + parent_length > arr_len:
            raise ValueError(
                f"malformed Arrow column `{col_name}`: child length {arr_len} is too short "
                f"for parent slice [{parent_offset}, {parent_offset + parent_length})"
            )
        eff_length = parent_length
    else:
        eff_length = arr_len

    eff_offset = arr_off + parent_offset

    if n_bufs < required_buffers:
        raise ValueError(
            f"malformed Arrow column `{col_name}`: expected at least {required_buffers} "
            f"buffer(s), got {n_bufs}"
        )
    if n_bufs > 0 and not bool(array.buffers):
        raise ValueError(
            f"malformed Arrow column `{col_name}`: n_buffers={n_bufs} with null buffers array"
        )

    validity_ptr = int(array.buffers[0] or 0) if n_bufs >= 1 else 0
    if null_count > 0 and validity_ptr == 0:
        raise ValueError(
            f"malformed Arrow column `{col_name}`: null_count={null_count} with null validity buffer"
        )
    return eff_offset, eff_length, validity_ptr


def _decode_arrow_primitive_column(
    col_name: str,
    schema: _ArrowSchema,
    array: _ArrowArray,
    *,
    parent_offset: int = 0,
    parent_length: int | None = None,
    parent_validity_ptr: int = 0,
) -> dict[str, Any]:
    fmt = (schema.format or b"").decode("ascii", errors="replace")

    def _is_valid(i: int, child_validity_ptr: int, eff_offset: int) -> bool:
        if parent_validity_ptr and not _arrow_bit_is_set(
            parent_validity_ptr, parent_offset + i
        ):
            return False
        if child_validity_ptr and not _arrow_bit_is_set(
            child_validity_ptr, eff_offset + i
        ):
            return False
        return True

    # Dictionary-encoded column (categorical / factor / Arrow dictionary)
    has_schema_dict = bool(schema.dictionary)
    has_array_dict = bool(array.dictionary)
    if has_schema_dict != has_array_dict:
        raise ValueError(
            f"malformed Arrow dictionary column `{col_name}`: schema/array dictionary mismatch"
        )
    if has_schema_dict and has_array_dict:
        if fmt not in _ARROW_INT_CTYPES:
            raise TypeError(
                f"unsupported Arrow dictionary index format {fmt!r} in column `{col_name}`"
            )
        eff_offset, eff_length, validity_ptr = _validate_arrow_array_header(
            col_name,
            array,
            required_buffers=2,
            parent_offset=parent_offset,
            parent_length=parent_length,
        )
        dict_col = _decode_arrow_primitive_column(
            f"{col_name}.dictionary",
            schema.dictionary.contents,
            array.dictionary.contents,
        )
        if dict_col["kind"] != "str":
            raise TypeError(
                f"unsupported non-string Arrow dictionary values ({dict_col['kind']}) "
                f"in column `{col_name}`"
            )
        levels = list(dict_col["values"])
        if any(v is None for v in levels):
            raise ValueError(
                f"categorical column `{col_name}` contains a null level in dictionary"
            )
        ctype = _ARROW_INT_CTYPES[fmt]
        elem_size = ctypes.sizeof(ctype)
        data_ptr = int(array.buffers[1] or 0)
        if eff_length > 0 and data_ptr == 0:
            raise ValueError(
                f"malformed Arrow dictionary column `{col_name}`: null index buffer for length {eff_length}"
            )
        codes: list[int | None] = []
        n_levels = len(levels)
        for i in range(eff_length):
            if not _is_valid(i, validity_ptr, eff_offset):
                codes.append(None)
            else:
                idx = eff_offset + i
                code = int(ctype.from_address(data_ptr + idx * elem_size).value)
                if code < 0 or code >= n_levels:
                    raise ValueError(
                        f"malformed Arrow dictionary column `{col_name}`: index {code} out of "
                        f"bounds [0, {n_levels}) at row {i + 1}"
                    )
                codes.append(code)
        return {"name": col_name, "kind": "categorical", "levels": levels, "codes": codes}

    if fmt in _ARROW_INT_CTYPES:
        eff_offset, eff_length, validity_ptr = _validate_arrow_array_header(
            col_name,
            array,
            required_buffers=2,
            parent_offset=parent_offset,
            parent_length=parent_length,
        )
        ctype = _ARROW_INT_CTYPES[fmt]
        elem_size = ctypes.sizeof(ctype)
        data_ptr = int(array.buffers[1] or 0)
        if eff_length > 0 and data_ptr == 0:
            raise ValueError(
                f"malformed Arrow integer column `{col_name}`: null data buffer for length {eff_length}"
            )
        vals: list[int | None] = []
        for i in range(eff_length):
            if not _is_valid(i, validity_ptr, eff_offset):
                vals.append(None)
            else:
                idx = eff_offset + i
                v = int(ctype.from_address(data_ptr + idx * elem_size).value)
                if v > (1 << 63) - 1 or v < -(1 << 63):
                    raise ValueError(
                        f"integer value {v} out of 64-bit signed range at row {i + 1}, "
                        f"column `{col_name}`"
                    )
                vals.append(v)
        return {"name": col_name, "kind": "int", "values": vals}

    if fmt in _ARROW_FLOAT_CTYPES:
        eff_offset, eff_length, validity_ptr = _validate_arrow_array_header(
            col_name,
            array,
            required_buffers=2,
            parent_offset=parent_offset,
            parent_length=parent_length,
        )
        ctype = _ARROW_FLOAT_CTYPES[fmt]
        elem_size = ctypes.sizeof(ctype)
        data_ptr = int(array.buffers[1] or 0)
        if eff_length > 0 and data_ptr == 0:
            raise ValueError(
                f"malformed Arrow float column `{col_name}`: null data buffer for length {eff_length}"
            )
        vals_f: list[float | str | None] = []
        for i in range(eff_length):
            if not _is_valid(i, validity_ptr, eff_offset):
                vals_f.append(None)
            else:
                idx = eff_offset + i
                v = float(ctype.from_address(data_ptr + idx * elem_size).value)
                vals_f.append(_encode_float_wire(v))
        return {"name": col_name, "kind": "float", "values": vals_f}

    if fmt == "b":
        eff_offset, eff_length, validity_ptr = _validate_arrow_array_header(
            col_name,
            array,
            required_buffers=2,
            parent_offset=parent_offset,
            parent_length=parent_length,
        )
        data_ptr = int(array.buffers[1] or 0)
        if eff_length > 0 and data_ptr == 0:
            raise ValueError(
                f"malformed Arrow boolean column `{col_name}`: null data buffer for length {eff_length}"
            )
        vals_b: list[bool | None] = []
        for i in range(eff_length):
            if not _is_valid(i, validity_ptr, eff_offset):
                vals_b.append(None)
            else:
                idx = eff_offset + i
                vals_b.append(_arrow_bit_is_set(data_ptr, idx))
        return {"name": col_name, "kind": "bool", "values": vals_b}

    if fmt in ("u", "U"):
        eff_offset, eff_length, validity_ptr = _validate_arrow_array_header(
            col_name,
            array,
            required_buffers=3,
            parent_offset=parent_offset,
            parent_length=parent_length,
        )
        off_ctype = ctypes.c_int32 if fmt == "u" else ctypes.c_int64
        off_size = ctypes.sizeof(off_ctype)
        offsets_ptr = int(array.buffers[1] or 0)
        data_ptr = int(array.buffers[2] or 0)
        if eff_length > 0 and offsets_ptr == 0:
            raise ValueError(
                f"malformed Arrow string column `{col_name}`: null offsets buffer for length {eff_length}"
            )
        vals_s: list[str | None] = []
        for i in range(eff_length):
            if not _is_valid(i, validity_ptr, eff_offset):
                vals_s.append(None)
            else:
                idx = eff_offset + i
                start = int(off_ctype.from_address(offsets_ptr + idx * off_size).value)
                end = int(off_ctype.from_address(offsets_ptr + (idx + 1) * off_size).value)
                if start < 0 or end < start:
                    raise ValueError(
                        f"malformed Arrow string column `{col_name}`: invalid byte offsets "
                        f"[{start}, {end}) at row {i + 1}"
                    )
                if end > start:
                    if data_ptr == 0:
                        raise ValueError(
                            f"malformed Arrow string column `{col_name}`: null data buffer "
                            f"for non-empty string at row {i + 1}"
                        )
                    raw_bytes = ctypes.string_at(data_ptr + start, end - start)
                else:
                    raw_bytes = b""
                vals_s.append(raw_bytes.decode("utf-8"))
        return {"name": col_name, "kind": "str", "values": vals_s}

    if fmt == "vu":
        # Arrow Binary/String View C Data Interface layout:
        #   buffers[0]: validity bitmap (nullable)
        #   buffers[1]: 16-byte view structs
        #   buffers[2 .. n_buffers - 2]: variadic data buffers (count = n_buffers - 3)
        #   buffers[n_buffers - 1]: int64 variadic buffer sizes array (length = n_buffers - 3)
        eff_offset, eff_length, validity_ptr = _validate_arrow_array_header(
            col_name,
            array,
            required_buffers=3,
            parent_offset=parent_offset,
            parent_length=parent_length,
        )
        n_bufs = int(array.n_buffers)
        views_ptr = int(array.buffers[1] or 0)
        if eff_length > 0 and views_ptr == 0:
            raise ValueError(
                f"malformed Arrow utf8_view column `{col_name}`: null views buffer for length {eff_length}"
            )
        n_variadic = n_bufs - 3
        variadic_sizes: list[int] = []
        if n_variadic > 0:
            sizes_ptr = int(array.buffers[n_bufs - 1] or 0)
            if sizes_ptr == 0:
                raise ValueError(
                    f"malformed Arrow utf8_view column `{col_name}`: null variadic buffer sizes pointer"
                )
            for k in range(n_variadic):
                sz = int(ctypes.c_int64.from_address(sizes_ptr + k * 8).value)
                if sz < 0:
                    raise ValueError(
                        f"malformed Arrow utf8_view column `{col_name}`: negative variadic buffer size {sz}"
                    )
                variadic_sizes.append(sz)

        vals_sv: list[str | None] = []
        for i in range(eff_length):
            if not _is_valid(i, validity_ptr, eff_offset):
                vals_sv.append(None)
            else:
                idx = eff_offset + i
                base = views_ptr + idx * 16
                slen = int(ctypes.c_int32.from_address(base).value)
                if slen < 0:
                    raise ValueError(
                        f"malformed Arrow utf8_view column `{col_name}`: negative string length "
                        f"{slen} at row {i + 1}"
                    )
                if slen <= 12:
                    raw_bytes = ctypes.string_at(base + 4, slen) if slen > 0 else b""
                else:
                    buf_idx = int(ctypes.c_int32.from_address(base + 8).value)
                    buf_off = int(ctypes.c_int32.from_address(base + 12).value)
                    if buf_idx < 0 or buf_idx >= n_variadic:
                        raise ValueError(
                            f"malformed Arrow utf8_view column `{col_name}`: variadic buffer "
                            f"index {buf_idx} out of bounds [0, {n_variadic}) at row {i + 1}"
                        )
                    if buf_off < 0 or buf_off + slen > variadic_sizes[buf_idx]:
                        raise ValueError(
                            f"malformed Arrow utf8_view column `{col_name}`: byte range "
                            f"[{buf_off}, {buf_off + slen}) exceeds variadic buffer {buf_idx} "
                            f"size {variadic_sizes[buf_idx]} at row {i + 1}"
                        )
                    data_buf_ptr = int(array.buffers[2 + buf_idx] or 0)
                    if data_buf_ptr == 0:
                        raise ValueError(
                            f"malformed Arrow utf8_view column `{col_name}`: null variadic data "
                            f"buffer {buf_idx} at row {i + 1}"
                        )
                    raw_bytes = ctypes.string_at(data_buf_ptr + buf_off, slen)
                vals_sv.append(raw_bytes.decode("utf-8"))
        return {"name": col_name, "kind": "str", "values": vals_sv}

    raise TypeError(
        f"unsupported Arrow column type `{fmt}` for column `{col_name}` "
        "(supported types: numeric, integer, boolean, UTF-8 string, categorical/dictionary)"
    )


def _merge_arrow_column_chunks(chunks: list[dict[str, Any]]) -> dict[str, Any]:
    if len(chunks) == 1:
        return chunks[0]
    first = chunks[0]
    name = first["name"]
    kind = first["kind"]
    if kind == "categorical":
        # If all chunks share identical dictionary levels, keep categorical directly.
        if all(c["kind"] == "categorical" and c["levels"] == first["levels"] for c in chunks):
            merged_codes: list[int | None] = []
            for c in chunks:
                merged_codes.extend(c["codes"])
            return {
                "name": name,
                "kind": "categorical",
                "levels": list(first["levels"]),
                "codes": merged_codes,
            }
        # Different per-batch dictionaries: materialize as strings for unified sorting in Rust.
        merged_strs: list[str | None] = []
        for c in chunks:
            lvls = c["levels"]
            for code in c["codes"]:
                merged_strs.append(None if code is None else lvls[code])
        return {"name": name, "kind": "str", "values": merged_strs}
    merged_vals: list[Any] = []
    for c in chunks:
        merged_vals.extend(c["values"])
    return {"name": name, "kind": kind, "values": merged_vals}


def _extract_from_arrow_schema_and_batches(
    schema: _ArrowSchema, batches: list[_ArrowArray]
) -> dict[str, Any]:
    fmt = (schema.format or b"").decode("ascii", errors="replace")
    if fmt != "+s":
        raise TypeError(
            f"expected struct/record-batch Arrow schema (`+s`), got `{fmt}`"
        )
    n_cols = int(schema.n_children)
    if n_cols <= 0:
        raise ValueError("tabular input has 0 columns")
    if not bool(schema.children):
        raise ValueError("malformed Arrow struct schema: n_children > 0 with null children pointer")

    col_names: list[str] = []
    seen: set[str] = set()
    for c in range(n_cols):
        if not bool(schema.children[c]):
            raise ValueError(f"malformed Arrow struct schema: null child schema at column {c + 1}")
        child_schema = schema.children[c].contents
        raw_name = (child_schema.name or b"").decode("utf-8", errors="replace").strip()
        if not raw_name:
            raise ValueError(f"empty column header at column {c + 1}")
        if raw_name in seen:
            raise ValueError(f"duplicate column header `{raw_name}`")
        seen.add(raw_name)
        col_names.append(raw_name)

    validated_batches: list[tuple[_ArrowArray, int, int, int]] = []
    total_rows = 0
    for b_idx, batch in enumerate(batches):
        b_len = int(batch.length)
        b_off = int(batch.offset)
        b_n_children = int(batch.n_children)
        b_n_bufs = int(batch.n_buffers)
        b_null_count = int(batch.null_count)
        if b_len < 0:
            raise ValueError(f"malformed Arrow struct batch {b_idx}: negative length {b_len}")
        if b_off < 0:
            raise ValueError(f"malformed Arrow struct batch {b_idx}: negative offset {b_off}")
        if b_n_children != n_cols:
            raise ValueError(
                f"malformed Arrow struct batch {b_idx}: expected {n_cols} children, got {b_n_children}"
            )
        if b_n_bufs < 0:
            raise ValueError(f"malformed Arrow struct batch {b_idx}: negative n_buffers {b_n_bufs}")
        if b_null_count < -1:
            raise ValueError(
                f"malformed Arrow struct batch {b_idx}: invalid null_count {b_null_count}"
            )
        if b_n_bufs > 0 and not bool(batch.buffers):
            raise ValueError(
                f"malformed Arrow struct batch {b_idx}: n_buffers={b_n_bufs} with null buffers array"
            )
        parent_validity_ptr = int(batch.buffers[0] or 0) if b_n_bufs >= 1 else 0
        if b_null_count > 0 and parent_validity_ptr == 0:
            raise ValueError(
                f"malformed Arrow struct batch {b_idx}: null_count={b_null_count} with null validity buffer"
            )
        if b_len == 0:
            continue
        if not bool(batch.children):
            raise ValueError(
                f"malformed Arrow struct batch {b_idx}: n_children={b_n_children} with null children pointer"
            )
        total_rows += b_len
        validated_batches.append((batch, b_off, b_len, parent_validity_ptr))

    if total_rows == 0:
        raise ValueError("tabular input has 0 data rows")

    columns: list[dict[str, Any]] = []
    for c in range(n_cols):
        child_schema = schema.children[c].contents
        chunks: list[dict[str, Any]] = []
        for batch, b_off, b_len, parent_validity_ptr in validated_batches:
            if not bool(batch.children[c]):
                raise ValueError(
                    f"malformed Arrow struct batch: null child array pointer for column `{col_names[c]}`"
                )
            chunks.append(
                _decode_arrow_primitive_column(
                    col_names[c],
                    child_schema,
                    batch.children[c].contents,
                    parent_offset=b_off,
                    parent_length=b_len,
                    parent_validity_ptr=parent_validity_ptr,
                )
            )
        columns.append(_merge_arrow_column_chunks(chunks))

    return {
        TABULAR_WIRE_KEY: True,
        "format": "dataframe",
        "n_rows": total_rows,
        "columns": columns,
    }


def _extract_via_arrow_pycapsule(obj: Any) -> dict[str, Any]:
    if hasattr(obj, "__arrow_c_stream__"):
        capsule = obj.__arrow_c_stream__()
        stream_ptr = _PyCapsule_GetPointer(capsule, b"arrow_array_stream")
        if not stream_ptr:
            raise ValueError("invalid Arrow C stream PyCapsule")
        stream = _ArrowArrayStream.from_address(stream_ptr)
        schema = _ArrowSchema()
        rc = stream.get_schema(ctypes.byref(stream), ctypes.byref(schema))
        if rc != 0:
            err_fn = stream.get_last_error
            msg = err_fn(ctypes.byref(stream)) if err_fn else None
            detail = msg.decode("utf-8", errors="replace") if msg else f"errno {rc}"
            raise ValueError(f"Arrow stream get_schema failed: {detail}")
        batches: list[_ArrowArray] = []
        try:
            while True:
                batch = _ArrowArray()
                rc = stream.get_next(ctypes.byref(stream), ctypes.byref(batch))
                if rc != 0:
                    err_fn = stream.get_last_error
                    msg = err_fn(ctypes.byref(stream)) if err_fn else None
                    detail = msg.decode("utf-8", errors="replace") if msg else f"errno {rc}"
                    raise ValueError(f"Arrow stream get_next failed: {detail}")
                if not bool(batch.release):
                    break
                batches.append(batch)
            return _extract_from_arrow_schema_and_batches(schema, batches)
        finally:
            for b in batches:
                if bool(b.release):
                    b.release(ctypes.byref(b))
            if bool(schema.release):
                schema.release(ctypes.byref(schema))

    if hasattr(obj, "__arrow_c_array__"):
        schema_cap, array_cap = obj.__arrow_c_array__()
        schema_ptr = _PyCapsule_GetPointer(schema_cap, b"arrow_schema")
        array_ptr = _PyCapsule_GetPointer(array_cap, b"arrow_array")
        if not schema_ptr or not array_ptr:
            raise ValueError("invalid Arrow C array PyCapsule")
        schema = _ArrowSchema.from_address(schema_ptr)
        array = _ArrowArray.from_address(array_ptr)
        return _extract_from_arrow_schema_and_batches(schema, [array])

    raise TypeError(f"object of type {type(obj).__name__} does not expose Arrow PyCapsule")


# ============================================================================
# Duck-Typed Column Protocol Extraction (pandas / polars / pyarrow / mocks)
# ============================================================================


def _is_missing_scalar(val: Any) -> bool:
    if val is None:
        return True
    # Detect pandas.NA / pandas.NaT / numpy.ma.masked without importing pandas or numpy.
    cls_name = type(val).__name__
    mod_name = type(val).__module__
    if cls_name in ("NAType", "NaTType", "MaskedConstant"):
        return True
    if mod_name.startswith(("pandas", "numpy")) and cls_name in ("NAType", "NaTType"):
        return True
    if isinstance(val, float) and math.isnan(val):
        return True
    # Handle numpy scalar floats (`np.float64(nan)`).
    if hasattr(val, "item") and callable(val.item) and not isinstance(val, (dict, list)):
        try:
            inner = val.item()
            if inner is None:
                return True
            if isinstance(inner, float) and math.isnan(inner):
                return True
        except Exception:
            pass
    return False


def _encode_float_wire(val: float) -> float | str:
    if math.isnan(val):
        return "NaN"
    if math.isinf(val):
        return "Inf" if val > 0 else "-Inf"
    return val


def _unwrap_scalar(val: Any) -> Any:
    if _is_missing_scalar(val):
        if isinstance(val, float) and math.isnan(val):
            return float("nan")
        if hasattr(val, "item") and callable(val.item):
            try:
                inner = val.item()
                if isinstance(inner, float) and math.isnan(inner):
                    return float("nan")
            except Exception:
                pass
        return None
    if hasattr(val, "item") and callable(val.item) and not isinstance(val, (dict, list, str, bytes)):
        try:
            return val.item()
        except Exception:
            pass
    return val


def _extract_categorical_series(col_name: str, col_obj: Any) -> dict[str, Any] | None:
    """Detect pandas Categorical / polars Categorical / Enum / duck-typed categorical columns."""
    dtype = getattr(col_obj, "dtype", None)
    dtype_name = str(dtype) if dtype is not None else ""

    # Pandas Series with CategoricalDtype: `col.cat.categories` and `col.cat.codes`
    cat_acc = getattr(col_obj, "cat", None)
    if cat_acc is not None and hasattr(cat_acc, "categories") and hasattr(cat_acc, "codes"):
        raw_cats = list(cat_acc.categories)
        levels: list[str] = []
        for idx, lv in enumerate(raw_cats):
            lv_u = _unwrap_scalar(lv)
            if lv_u is None or not isinstance(lv_u, str):
                raise TypeError(
                    f"categorical column `{col_name}` level {idx + 1} must be a string, "
                    f"got {type(lv).__name__}"
                )
            levels.append(lv_u)
        raw_codes = list(cat_acc.codes)
        codes = [None if int(_unwrap_scalar(c)) < 0 else int(_unwrap_scalar(c)) for c in raw_codes]
        return {"name": col_name, "kind": "categorical", "levels": levels, "codes": codes}

    # Polars Enum / Categorical: `dtype.categories` or `col.cat.get_categories()`
    if dtype is not None and dtype_name in ("Categorical", "Enum") or (
        dtype is not None and type(dtype).__name__ in ("Categorical", "Enum")
    ):
        cats_obj = getattr(dtype, "categories", None)
        if cats_obj is None and cat_acc is not None and hasattr(cat_acc, "get_categories"):
            cats_obj = cat_acc.get_categories()
        if cats_obj is not None:
            raw_cats = list(cats_obj.to_list() if hasattr(cats_obj, "to_list") else cats_obj)
            levels = [str(_unwrap_scalar(c)) for c in raw_cats]
            vals = list(col_obj.to_list() if hasattr(col_obj, "to_list") else col_obj)
            lvl_idx = {lv: i for i, lv in enumerate(levels)}
            codes = []
            for v in vals:
                vu = _unwrap_scalar(v)
                codes.append(None if vu is None else lvl_idx[str(vu)])
            return {"name": col_name, "kind": "categorical", "levels": levels, "codes": codes}

    return None


def _series_to_list(col_obj: Any) -> list[Any]:
    if hasattr(col_obj, "to_pylist") and callable(col_obj.to_pylist):
        return list(col_obj.to_pylist())
    if hasattr(col_obj, "to_list") and callable(col_obj.to_list):
        return list(col_obj.to_list())
    if hasattr(col_obj, "tolist") and callable(col_obj.tolist):
        return list(col_obj.tolist())
    return list(col_obj)


def _classify_python_column(col_name: str, col_obj: Any) -> dict[str, Any]:
    cat = _extract_categorical_series(col_name, col_obj)
    if cat is not None:
        return cat

    raw_values = _series_to_list(col_obj)
    unwrapped = [_unwrap_scalar(v) for v in raw_values]

    # Inspect non-None values to classify column dtype strictly (reject mixed/unsupported types!).
    has_bool = False
    has_int = False
    has_float = False
    has_str = False
    other_types: set[str] = set()

    for v in unwrapped:
        if v is None:
            continue
        if isinstance(v, bool):
            has_bool = True
        elif isinstance(v, int):
            has_int = True
        elif isinstance(v, float):
            has_float = True
        elif isinstance(v, str):
            has_str = True
        else:
            other_types.add(type(v).__name__)

    if other_types:
        bad = ", ".join(sorted(other_types))
        raise TypeError(
            f"unsupported value type(s) ({bad}) in column `{col_name}` "
            "(supported types: numeric, integer, boolean, string, categorical)"
        )

    # Reject mixed incompatible types (e.g. strings mixed with numbers, or bools mixed with strings).
    if has_str and (has_int or has_float or has_bool):
        raise TypeError(
            f"mixed string and non-string values in column `{col_name}`; "
            "each tabular column must have a single homogeneous type"
        )
    if has_bool and (has_int or has_float):
        raise TypeError(
            f"mixed boolean and numeric values in column `{col_name}`; "
            "each tabular column must have a single homogeneous type"
        )

    if has_str:
        return {"name": col_name, "kind": "str", "values": unwrapped}
    if has_float:
        encoded_f = [
            None if v is None else _encode_float_wire(float(v)) for v in unwrapped
        ]
        return {"name": col_name, "kind": "float", "values": encoded_f}
    if has_int:
        return {"name": col_name, "kind": "int", "values": unwrapped}
    if has_bool:
        return {"name": col_name, "kind": "bool", "values": unwrapped}

    # All-null column: emit float of None so Rust reports the exact row-1 missing value error.
    return {"name": col_name, "kind": "float", "values": [None] * len(unwrapped)}


def extract_tabular_payload(df: Any) -> dict[str, Any]:
    """Extract a canonical ``__numenomics_tabular__`` columnar payload dict from ``df``.

    Supports ``pandas.DataFrame``, ``polars.DataFrame``, ``pyarrow.Table``,
    ``pyarrow.RecordBatch``, any Arrow PyCapsule provider, and duck-typed column tables.
    """
    if not is_tabular(df):
        raise TypeError(
            f"expected a tabular DataFrame/Table (pandas, polars, pyarrow, Arrow PyCapsule, "
            f"or column table), got {type(df).__name__}"
        )

    # Prefer explicit pandas/column extraction for pandas DataFrames so pandas Categorical
    # levels & duplicate column names are handled cleanly even on pandas versions with
    # partial Arrow PyCapsule support; use Arrow PyCapsule first for Arrow-native objects
    # (pyarrow, polars, duckdb, custom PyCapsule objects).
    mod = type(df).__module__ or ""
    is_pandas_like = mod.startswith("pandas") or (
        hasattr(df, "iloc") and hasattr(df, "dtypes") and hasattr(df, "columns")
    )

    if not is_pandas_like and (
        hasattr(df, "__arrow_c_stream__") or hasattr(df, "__arrow_c_array__")
    ):
        return _extract_via_arrow_pycapsule(df)

    # PyArrow Table / RecordBatch fallback (if PyCapsule absent)
    if hasattr(df, "column_names") and callable(getattr(df, "column", None)):
        col_names_raw = list(df.column_names)
        if not col_names_raw:
            raise ValueError("tabular input has 0 columns")
        seen: set[str] = set()
        columns: list[dict[str, Any]] = []
        n_rows: int | None = None
        for idx, raw_name in enumerate(col_names_raw):
            name = str(raw_name).strip()
            if not name:
                raise ValueError(f"empty column header at column {idx + 1}")
            if name in seen:
                raise ValueError(f"duplicate column header `{name}`")
            seen.add(name)
            col_spec = _classify_python_column(name, df.column(idx))
            col_len = len(col_spec.get("values", col_spec.get("codes", [])))
            if n_rows is None:
                n_rows = col_len
            elif col_len != n_rows:
                raise ValueError(
                    f"column `{name}` has {col_len} row(s), expected {n_rows}"
                )
            columns.append(col_spec)
        if not n_rows:
            raise ValueError("tabular input has 0 data rows")
        return {
            TABULAR_WIRE_KEY: True,
            "format": "dataframe",
            "n_rows": n_rows,
            "columns": columns,
        }

    # Column-protocol extraction (pandas.DataFrame, polars.DataFrame, duck-typed tables)
    raw_cols = list(df.columns)
    if not raw_cols:
        raise ValueError("tabular input has 0 columns")

    seen_names: set[str] = set()
    col_names: list[str] = []
    for idx, raw_name in enumerate(raw_cols):
        if raw_name is None or not isinstance(raw_name, str):
            name = "" if raw_name is None else str(raw_name)
        else:
            name = raw_name
        name = name.strip()
        if not name:
            raise ValueError(f"empty column header at column {idx + 1}")
        if name in seen_names:
            raise ValueError(f"duplicate column header `{name}`")
        seen_names.add(name)
        col_names.append(name)

    use_iloc = hasattr(df, "iloc")
    use_get_columns = callable(getattr(df, "get_columns", None))
    series_list = list(df.get_columns()) if use_get_columns else None

    columns = []
    n_rows = None
    for idx, name in enumerate(col_names):
        if series_list is not None:
            col_obj = series_list[idx]
        elif use_iloc:
            col_obj = df.iloc[:, idx]
        else:
            col_obj = df[name]
        col_spec = _classify_python_column(name, col_obj)
        col_len = len(col_spec.get("values", col_spec.get("codes", [])))
        if n_rows is None:
            n_rows = col_len
        elif col_len != n_rows:
            raise ValueError(
                f"column `{name}` has {col_len} row(s), expected {n_rows}"
            )
        columns.append(col_spec)

    if not n_rows:
        raise ValueError("tabular input has 0 data rows")

    return {
        TABULAR_WIRE_KEY: True,
        "format": "dataframe",
        "n_rows": n_rows,
        "columns": columns,
    }


# ============================================================================
# Pure-Python `.num` Model-Typed Fallback (when `_numenomics` wheel is absent)
# ============================================================================

_MODEL_HEADER_PREFIX_RE = re.compile(
    r"\bmodel\s+([A-Za-z_][A-Za-z0-9_]*)\s*(?:\[([^\]]*)\])?\s*\(",
    re.DOTALL,
)
_OBSERVE_VAR_RE = re.compile(r"\bobserve\s+([A-Za-z_][A-Za-z0-9_]*)")


def _find_model_headers(cleaned: str) -> list[tuple[str, str, str, int]]:
    """Find `.num` model headers with balanced parentheses (handles `interval(0, 1)[Obs]`, etc.)."""
    headers: list[tuple[str, str, str, int]] = []
    pos = 0
    n = len(cleaned)
    while pos < n:
        m = _MODEL_HEADER_PREFIX_RE.search(cleaned, pos)
        if m is None:
            break
        depth = 1
        i = m.end()
        while i < n and depth > 0:
            ch = cleaned[i]
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
            i += 1
        if depth != 0:
            pos = m.end()
            continue
        param_block = cleaned[m.end() : i - 1]
        j = i
        while j < n and cleaned[j].isspace():
            j += 1
        if j < n and cleaned[j] == "{":
            headers.append((m.group(1), m.group(2) or "", param_block, j + 1))
            pos = j + 1
        else:
            pos = i
    return headers


@dataclass(frozen=True)
class _ParsedDim:
    name: str
    static_size: int | None


@dataclass(frozen=True)
class _ParsedVar:
    name: str
    dtype: str  # "real", "int", "bool", "index"
    codomain: str | None
    dims: tuple[str, ...]
    lower: float | None
    upper: float | None
    type_desc: str


def _split_top_level_commas(text: str) -> list[str]:
    parts: list[str] = []
    depth = 0
    start = 0
    for i, ch in enumerate(text):
        if ch in "([":
            depth += 1
        elif ch in ")]":
            depth -= 1
        elif ch == "," and depth == 0:
            part = text[start:i].strip()
            if part:
                parts.append(part)
            start = i + 1
    tail = text[start:].strip()
    if tail:
        parts.append(tail)
    return parts


def _parse_num_model_signature(
    source: str, model_name: str | None
) -> tuple[str, dict[str, _ParsedDim], list[_ParsedVar], set[str]]:
    # Strip line comments (`// ...`).
    cleaned = re.sub(r"//[^\n]*", "", source)
    matches = _find_model_headers(cleaned)
    if not matches:
        raise ValueError("failed to parse `.num` model header")
    chosen = matches[0]
    if model_name is not None:
        for hdr in matches:
            if hdr[0] == model_name:
                chosen = hdr
                break
        else:
            raise ValueError(f"model `{model_name}` not found in `.num` source")

    mname, dim_block, param_block, body_start = chosen

    dims: dict[str, _ParsedDim] = {}
    for entry in _split_top_level_commas(dim_block):
        static_size: int | None = None
        if "=" in entry:
            lhs, rhs = entry.split("=", 1)
            entry = lhs.strip()
            static_size = int(rhs.strip())
        if ":" in entry:
            entry = entry.split(":", 1)[0].strip()
        if entry.startswith("seq "):
            entry = entry[4:].strip()
        if entry:
            dims[entry] = _ParsedDim(name=entry, static_size=static_size)

    vars_out: list[_ParsedVar] = []
    for param in _split_top_level_commas(param_block):
        if ":" not in param:
            continue
        vname, raw_ty = param.split(":", 1)
        vname = vname.strip()
        raw_ty = raw_ty.strip()
        vars_out.append(_parse_var_type(vname, raw_ty))

    observed_vars = set(_OBSERVE_VAR_RE.findall(cleaned[body_start:]))
    return mname, dims, vars_out, observed_vars


def _parse_var_type(name: str, raw_ty: str) -> _ParsedVar:
    ty = raw_ty.strip()
    if ty.startswith("index["):
        # index[Group] or index[Group][Obs]
        m = re.fullmatch(
            r"index\[\s*([A-Za-z_][A-Za-z0-9_]*)\s*\](?:\[\s*([^\]]+)\s*\])?", ty
        )
        if not m:
            raise ValueError(f"unsupported index type `{ty}` for `{name}`")
        codomain = m.group(1)
        vdims = tuple(d.strip() for d in m.group(2).split(",") if d.strip()) if m.group(2) else ()
        return _ParsedVar(
            name=name,
            dtype="index",
            codomain=codomain,
            dims=vdims,
            lower=None,
            upper=None,
            type_desc=ty,
        )

    vdims: tuple[str, ...] = ()
    base = ty
    if ty.endswith("]") and "[" in ty:
        bracket_idx = ty.rfind("[")
        inner = ty[bracket_idx + 1 : -1]
        base = ty[:bracket_idx].strip()
        vdims = tuple(d.strip() for d in inner.split(",") if d.strip())

    lower: float | None = None
    upper: float | None = None
    if base == "positive":
        dtype = "real"
        lower = 0.0
    elif base == "unit":
        dtype = "real"
        lower = 0.0
        upper = 1.0
    elif base.startswith("lower(") and base.endswith(")"):
        dtype = "real"
        try:
            lower = float(base[6:-1].strip())
        except ValueError:
            lower = None
    elif base.startswith("upper(") and base.endswith(")"):
        dtype = "real"
        try:
            upper = float(base[6:-1].strip())
        except ValueError:
            upper = None
    elif base.startswith("interval(") and base.endswith(")"):
        dtype = "real"
        parts = _split_top_level_commas(base[9:-1])
        if len(parts) == 2:
            try:
                lower = float(parts[0])
                upper = float(parts[1])
            except ValueError:
                pass
    elif base in ("real", "int", "bool"):
        dtype = base
    else:
        dtype = "real"

    return _ParsedVar(
        name=name,
        dtype=dtype,
        codomain=None,
        dims=vdims,
        lower=lower,
        upper=upper,
        type_desc=ty,
    )


def _find_prefixed_columns(headers: list[str], var_name: str) -> list[tuple[int, str]]:
    matches: list[tuple[int, int, str]] = []
    for col_idx, h in enumerate(headers):
        if not h.startswith(var_name):
            continue
        rest = h[len(var_name) :]
        idx_str: str | None = None
        if rest.startswith("[") and rest.endswith("]"):
            idx_str = rest[1:-1]
        elif rest.startswith(("_", ".")):
            idx_str = rest[1:]
        if idx_str is not None and idx_str.isdigit():
            matches.append((int(idx_str), col_idx, h))
    matches.sort(key=lambda t: (t[0], t[1]))
    return [(col_idx, name) for _, col_idx, name in matches]


def _record_dim_py(
    dims_spec: dict[str, _ParsedDim],
    dims_out: dict[str, int],
    dim_name: str,
    inferred: int,
    ctx: str,
) -> None:
    spec = dims_spec.get(dim_name)
    if spec is not None and spec.static_size is not None:
        if inferred != spec.static_size:
            raise ValueError(
                f"dimension `{dim_name}` for {ctx} has inferred size {inferred}, "
                f"expected static size {spec.static_size}"
            )
        dims_out[dim_name] = spec.static_size
        return
    if dim_name in dims_out and dims_out[dim_name] != inferred:
        raise ValueError(
            f"dimension `{dim_name}` conflict for {ctx}: inferred {inferred}, "
            f"previously bound as {dims_out[dim_name]}"
        )
    dims_out[dim_name] = inferred


def _decode_float_wire(val: Any, row_no: int, col_name: str) -> float:
    if val is None:
        raise ValueError(f"missing or non-finite value `null/NA` at row {row_no}, column `{col_name}`")
    if isinstance(val, str):
        raise ValueError(f"non-finite numeric value `{val}` at row {row_no}, column `{col_name}`")
    f = float(val)
    if not math.isfinite(f):
        raise ValueError(f"non-finite numeric value `{f}` at row {row_no}, column `{col_name}`")
    return f


def _extract_real_py(col: dict[str, Any], r: int, var: _ParsedVar) -> float:
    row_no = r + 1
    col_name = col["name"]
    kind = col["kind"]
    if kind == "float":
        val = _decode_float_wire(col["values"][r], row_no, col_name)
    elif kind == "int":
        raw = col["values"][r]
        if raw is None:
            raise ValueError(
                f"missing or non-finite value `null/NA` at row {row_no}, column `{col_name}`"
            )
        val = float(raw)
    elif kind == "bool":
        raise TypeError(
            f"expected numeric value at row {row_no}, column `{col_name}` bound to "
            f"`{var.name}: {var.type_desc}`, got boolean"
        )
    elif kind in ("str", "categorical"):
        if kind == "str":
            sample = col["values"][r]
            if sample is None:
                raise ValueError(
                    f"missing or non-finite value `null/NA` at row {row_no}, column `{col_name}`"
                )
        else:
            code = col["codes"][r]
            if code is None:
                raise ValueError(
                    f"missing or non-finite value `null/NA` at row {row_no}, column `{col_name}`"
                )
            sample = col["levels"][code]
        raise ValueError(
            f"cannot auto-encode string/categorical value `{sample}` at row {row_no}, "
            f"column `{col_name}` bound to `{var.name}: {var.type_desc}`: statistical contrast "
            "coding (dummy, one-hot, effect, or Helmert coding) must stay explicit (matching Stan); "
            "automatic label encoding is strictly restricted to hierarchical group IDs declared as "
            "`index[Group][Obs]`"
        )
    else:
        raise TypeError(f"unsupported column kind `{kind}` for column `{col_name}`")

    if var.lower is not None and val <= var.lower:
        raise ValueError(
            f"value {val} at row {row_no}, column `{col_name}` violates support `{var.type_desc}` "
            f"(must be > {var.lower})"
        )
    if var.upper is not None and val >= var.upper:
        raise ValueError(
            f"value {val} at row {row_no}, column `{col_name}` violates support `{var.type_desc}` "
            f"(must be < {var.upper})"
        )
    return val


def _extract_int_py(col: dict[str, Any], r: int, var: _ParsedVar) -> int:
    row_no = r + 1
    col_name = col["name"]
    kind = col["kind"]
    if kind == "int":
        raw = col["values"][r]
        if raw is None:
            raise ValueError(
                f"missing or non-finite value `null/NA` at row {row_no}, column `{col_name}`"
            )
        return int(raw)
    if kind == "float":
        f = _decode_float_wire(col["values"][r], row_no, col_name)
        if not f.is_integer():
            raise ValueError(
                f"expected integer at row {row_no}, column `{col_name}` bound to "
                f"`{var.name}: {var.type_desc}`, got non-integer float {f}"
            )
        return int(f)
    raise ValueError(
        f"expected integer at row {row_no}, column `{col_name}` bound to "
        f"`{var.name}: {var.type_desc}` (categorical string auto-encoding is strictly restricted "
        "to `index[Group][Obs]`)"
    )


def _extract_bool_py(col: dict[str, Any], r: int, var: _ParsedVar) -> bool:
    row_no = r + 1
    col_name = col["name"]
    kind = col["kind"]
    if kind == "bool":
        raw = col["values"][r]
        if raw is None:
            raise ValueError(
                f"missing or non-finite value `null/NA` at row {row_no}, column `{col_name}`"
            )
        return bool(raw)
    if kind == "int":
        raw = col["values"][r]
        if raw is None:
            raise ValueError(
                f"missing or non-finite value `null/NA` at row {row_no}, column `{col_name}`"
            )
        if raw in (0, 1):
            return bool(raw)
    raise ValueError(
        f"expected boolean at row {row_no}, column `{col_name}` bound to `{var.name}`"
    )


def _bind_payload_pure_python(
    payload: dict[str, Any],
    source: str,
    model_name: str | None = None,
    column_map: Mapping[str, str | list[str]] | None = None,
    known_dim_encodings: Mapping[str, list[str]] | None = None,
    allow_missing_observed: bool = False,
) -> TabularDataResult:
    mname, dims_spec, all_vars, observed_vars = _parse_num_model_signature(source, model_name)
    cols = payload["columns"]
    n_rows = int(payload["n_rows"])
    headers = [c["name"] for c in cols]
    header_index = {h: i for i, h in enumerate(headers)}

    norm_map: dict[str, list[str]] = {}
    if column_map:
        for k, v in column_map.items():
            if isinstance(v, str):
                norm_map[k] = [v]
            elif isinstance(v, (list, tuple)) and v and all(isinstance(x, str) for x in v):
                norm_map[k] = list(v)
            else:
                raise ValueError(
                    f"column_map entry `{k}` must be a column name string or non-empty list of strings"
                )

    used_cols: set[int] = set()
    bound_cols: dict[str, list[tuple[int, str]]] = {}
    unbound_2d: list[_ParsedVar] = []
    active_vars: list[_ParsedVar] = []
    warnings: list[str] = []

    for var in all_vars:
        rank = len(var.dims)
        if rank > 2:
            if allow_missing_observed and var.name in observed_vars:
                continue
            raise ValueError(
                f"tabular import does not support rank-{rank} data declaration "
                f"`{var.name}: {var.type_desc}`"
            )
        if var.name in norm_map:
            mapped = norm_map[var.name]
            if rank <= 1 and len(mapped) != 1:
                raise ValueError(
                    f"column_map for rank-{rank} data `{var.name}` must specify exactly 1 column"
                )
            pairs: list[tuple[int, str]] = []
            for cname in mapped:
                if cname not in header_index:
                    raise ValueError(
                        f"column_map maps `{var.name}` to missing column `{cname}` "
                        f"(available columns: {headers})"
                    )
                idx = header_index[cname]
                used_cols.add(idx)
                pairs.append((idx, cname))
            bound_cols[var.name] = pairs
            active_vars.append(var)
            continue

        if rank in (0, 1):
            if var.name in header_index:
                idx = header_index[var.name]
                used_cols.add(idx)
                bound_cols[var.name] = [(idx, var.name)]
                active_vars.append(var)
            elif allow_missing_observed and var.name in observed_vars:
                continue
            else:
                raise ValueError(
                    f"missing required column `{var.name}` for model data declaration "
                    f"`{var.name}: {var.type_desc}` (available columns: {headers})"
                )
        elif rank == 2:
            prefixed = _find_prefixed_columns(headers, var.name)
            if prefixed:
                for idx, _ in prefixed:
                    used_cols.add(idx)
                bound_cols[var.name] = prefixed
                active_vars.append(var)
            elif var.name in header_index:
                idx = header_index[var.name]
                used_cols.add(idx)
                bound_cols[var.name] = [(idx, var.name)]
                active_vars.append(var)
            elif allow_missing_observed and var.name in observed_vars:
                continue
            else:
                unbound_2d.append(var)
                active_vars.append(var)

    if len(unbound_2d) == 1:
        var = unbound_2d[0]
        remaining = [(i, h) for i, h in enumerate(headers) if i not in used_cols]
        if not remaining:
            raise ValueError(
                f"missing columns for 2D design matrix `{var.name}: {var.type_desc}`"
            )
        warnings.append(
            f"bound remaining tabular columns {[n for _, n in remaining]} to 2D data variable `{var.name}`"
        )
        for idx, _ in remaining:
            used_cols.add(idx)
        bound_cols[var.name] = remaining
    elif len(unbound_2d) > 1:
        raise ValueError(
            f"multiple 2D data declarations ({[v.name for v in unbound_2d]}) could not be matched automatically"
        )

    for idx, h in enumerate(headers):
        if idx not in used_cols:
            warnings.append(
                f"ignoring unused tabular column `{h}` (not declared as data in model `{mname}`)"
            )

    dims_out: dict[str, int] = {}
    group_encodings: dict[str, list[str]] = {}
    dim_encodings: dict[str, list[str]] = {}
    data_fields: dict[str, Any] = {}

    # Pre-pass: group all 1D index[Group][Obs] columns by shared codomain dimension.
    by_codomain: dict[str, list[_ParsedVar]] = {}
    for var in active_vars:
        if len(var.dims) == 1 and var.dtype == "index" and var.codomain is not None:
            by_codomain.setdefault(var.codomain, []).append(var)

    for codomain, vars_for_dim in by_codomain.items():
        known_base = known_dim_encodings.get(codomain) if known_dim_encodings else None
        force_categorical = known_base is not None
        int_entries: list[tuple[_ParsedVar, str, list[int]]] = []
        lbl_entries: list[tuple[_ParsedVar, str, list[str], list[str] | None]] = []

        for var in vars_for_dim:
            col_idx, col_name = bound_cols[var.name][0]
            col = cols[col_idx]
            _record_dim_py(dims_spec, dims_out, var.dims[0], n_rows, var.name)
            kind = col["kind"]
            if kind in ("int", "float"):
                ints: list[int] = []
                for r in range(n_rows):
                    row_no = r + 1
                    raw = col["values"][r]
                    if raw is None:
                        raise ValueError(
                            f"missing or non-finite group label `null/NA` at row {row_no}, "
                            f"column `{col_name}`"
                        )
                    if kind == "float":
                        f = _decode_float_wire(raw, row_no, col_name)
                        if not f.is_integer():
                            raise ValueError(
                                f"expected integer or categorical group ID at row {row_no}, "
                                f"column `{col_name}` bound to `{var.type_desc}`, got non-integer float {f}"
                            )
                        iv = int(f)
                    else:
                        iv = int(raw)
                    if not force_categorical and iv < 0:
                        raise ValueError(
                            f"negative group index {iv} at row {row_no}, column `{col_name}` "
                            f"bound to `{var.type_desc}`"
                        )
                    ints.append(iv)
                if force_categorical:
                    lbl_entries.append((var, col_name, [str(iv) for iv in ints], None))
                else:
                    int_entries.append((var, col_name, ints))
            elif kind == "str":
                labels: list[str] = []
                for r, raw in enumerate(col["values"]):
                    row_no = r + 1
                    if raw is None or not str(raw).strip():
                        raise ValueError(
                            f"missing or empty group label at row {row_no}, column `{col_name}`"
                        )
                    labels.append(str(raw).strip())
                lbl_entries.append((var, col_name, labels, None))
            elif kind == "categorical":
                lvls = [str(l).strip() for l in col["levels"]]
                if not lvls or any(not l for l in lvls) or len(set(lvls)) != len(lvls):
                    raise ValueError(
                        f"categorical column `{col_name}` has empty or duplicate levels"
                    )
                labels = []
                for r, code in enumerate(col["codes"]):
                    row_no = r + 1
                    if code is None:
                        raise ValueError(
                            f"missing or non-finite group label `NA` at row {row_no}, "
                            f"column `{col_name}`"
                        )
                    labels.append(lvls[code])
                lbl_entries.append((var, col_name, labels, lvls))
            else:
                raise TypeError(
                    f"column `{col_name}` of kind `{kind}` cannot bind to hierarchical group index "
                    f"`{var.name}: {var.type_desc}`"
                )

        if int_entries and lbl_entries:
            raise ValueError(
                f"cannot mix raw integer IDs (column `{int_entries[0][1]}`) and categorical "
                f"string labels (column `{lbl_entries[0][1]}`) for shared index dimension `{codomain}`"
            )

        if int_entries:
            global_min = min(min(ints) for _, _, ints in int_entries)
            global_max = max(max(ints) for _, _, ints in int_entries)
            inferred_g = global_max + 1
            if global_min >= 1:
                warnings.append(
                    f"integer group IDs for `{codomain}` start at {global_min}; "
                    f"kept verbatim as 0-based `.num` indices (inferred group dimension = {inferred_g})"
                )
            _record_dim_py(dims_spec, dims_out, codomain, inferred_g, codomain)
            for var, _, ints in int_entries:
                data_fields[var.name] = ints
        else:
            known_base = known_dim_encodings.get(codomain) if known_dim_encodings else None
            if allow_missing_observed and known_base is None:
                raise ValueError(
                    f"cannot encode categorical/string group labels for index dimension `{codomain}` "
                    f"during prediction without a training group dictionary (`dim_encodings` missing "
                    f"for `{codomain}`); fit from tabular data so `dim_encodings` is persisted in "
                    "the `.numfit` artifact, or pass explicit 0-based integer group IDs"
                )
            if known_base is not None:
                dictionary = list(known_base)
                seen_lbls = set(dictionary)
                unseen = sorted(
                    {
                        lbl
                        for _, _, labels, _ in lbl_entries
                        for lbl in labels
                        if lbl not in seen_lbls
                    }
                )
                dictionary.extend(unseen)
            else:
                first_exp = lbl_entries[0][3]
                if first_exp is not None and all(e[3] == first_exp for e in lbl_entries):
                    dictionary = list(first_exp)
                else:
                    uniq: set[str] = set()
                    for _, _, labels, exp in lbl_entries:
                        if exp:
                            uniq.update(exp)
                        uniq.update(labels)
                    dictionary = sorted(uniq)

            label_to_idx = {lbl: idx for idx, lbl in enumerate(dictionary)}
            _record_dim_py(dims_spec, dims_out, codomain, len(dictionary), codomain)
            dim_encodings[codomain] = list(dictionary)
            for var, _, labels, _ in lbl_entries:
                group_encodings[var.name] = list(dictionary)
                data_fields[var.name] = [label_to_idx[lbl] for lbl in labels]

    # Bind remaining scalar, 1D, and 2D columns.
    for var in active_vars:
        rank = len(var.dims)
        var_cols = bound_cols[var.name]
        if rank == 0:
            col = cols[var_cols[0][0]]
            if var.dtype == "real":
                vals_r = [_extract_real_py(col, r, var) for r in range(n_rows)]
                if any(v != vals_r[0] for v in vals_r[1:]):
                    raise ValueError(f"column `{col['name']}` bound to scalar `{var.name}` has varying values")
                data_fields[var.name] = vals_r[0]
            elif var.dtype == "int":
                vals_i = [_extract_int_py(col, r, var) for r in range(n_rows)]
                if any(v != vals_i[0] for v in vals_i[1:]):
                    raise ValueError(f"column `{col['name']}` bound to scalar `{var.name}` has varying values")
                data_fields[var.name] = vals_i[0]
            elif var.dtype == "bool":
                vals_b = [_extract_bool_py(col, r, var) for r in range(n_rows)]
                if any(v != vals_b[0] for v in vals_b[1:]):
                    raise ValueError(f"column `{col['name']}` bound to scalar `{var.name}` has varying values")
                data_fields[var.name] = vals_b[0]
            else:
                raise ValueError(f"scalar index data `{var.name}` is not supported for tabular import")
        elif rank == 1:
            if var.dtype == "index":
                continue
            col = cols[var_cols[0][0]]
            _record_dim_py(dims_spec, dims_out, var.dims[0], n_rows, var.name)
            if var.dtype == "real":
                data_fields[var.name] = [_extract_real_py(col, r, var) for r in range(n_rows)]
            elif var.dtype == "int":
                data_fields[var.name] = [_extract_int_py(col, r, var) for r in range(n_rows)]
            elif var.dtype == "bool":
                data_fields[var.name] = [_extract_bool_py(col, r, var) for r in range(n_rows)]
        elif rank == 2:
            _record_dim_py(dims_spec, dims_out, var.dims[0], n_rows, var.name)
            _record_dim_py(dims_spec, dims_out, var.dims[1], len(var_cols), var.name)
            mat: list[list[Any]] = []
            for r in range(n_rows):
                row_out: list[Any] = []
                for col_idx, _ in var_cols:
                    col = cols[col_idx]
                    if var.dtype == "real":
                        row_out.append(_extract_real_py(col, r, var))
                    elif var.dtype == "int":
                        row_out.append(_extract_int_py(col, r, var))
                    elif var.dtype == "bool":
                        row_out.append(_extract_bool_py(col, r, var))
                    else:
                        raise ValueError(f"2D index matrix `{var.name}` is not supported for tabular import")
                mat.append(row_out)
            data_fields[var.name] = mat

    final_data: dict[str, Any] = {"dims": dims_out}
    final_data.update(data_fields)
    return TabularDataResult(
        data=final_data,
        dims=dims_out,
        group_encodings=group_encodings,
        dim_encodings=dim_encodings,
        warnings=warnings,
        n_rows=n_rows,
        columns=headers,
    )


# ============================================================================
# Public Entry Point: `prepare_tabular_data`
# ============================================================================


def _try_native_module() -> Any | None:
    try:
        from . import _numenomics

        return _numenomics
    except ImportError:
        return None


def validate_tabular_result_for_predict(
    result: TabularDataResult,
    known_dim_encodings: Mapping[str, list[str]] | None,
) -> TabularDataResult:
    """Verify that a pre-bound `TabularDataResult` matches the fit's training `dim_encodings`."""
    if known_dim_encodings:
        for dim_name, train_levels in known_dim_encodings.items():
            expected = list(train_levels)
            pred_levels = result.dim_encodings.get(dim_name)
            if (
                pred_levels is None
                or len(pred_levels) < len(expected)
                or list(pred_levels[: len(expected)]) != expected
            ):
                raise ValueError(
                    f"TabularDataResult passed to predict() has incompatible or missing group "
                    f"encoding for index dimension `{dim_name}` (expected training prefix "
                    f"{expected!r}, got {pred_levels!r}); pass the DataFrame directly to "
                    f"`fit.predict(df)` / `fit.posterior_epred(df)` or call "
                    f"`prepare_tabular_data(df, model, known_dim_encodings=fit.dim_encodings, "
                    f"for_predict=True)`"
                )
    elif result.dim_encodings:
        dims_list = sorted(result.dim_encodings.keys())
        raise ValueError(
            f"cannot predict with categorically encoded TabularDataResult for index "
            f"dimension(s) {dims_list} because this fit has no persisted training group "
            f"dictionary (`dim_encodings` is empty); fit from tabular data so "
            f"`dim_encodings` is persisted, or pass explicit 0-based integer group IDs"
        )
    return result


def prepare_tabular_data(
    data: Any,
    source_or_model: Any,
    *,
    model: str | None = None,
    column_map: Mapping[str, str | list[str]] | None = None,
    known_dim_encodings: Mapping[str, list[str]] | None = None,
    for_predict: bool = False,
    fit_json: str | None = None,
) -> TabularDataResult:
    """Validate and convert a tabular DataFrame/Table against a `.num` model.

    Uses the native Rust ``numenomics_lower::tabular`` binder when ``numenomics._numenomics``
    is available and falls back to the matching pure-Python model-typed binder otherwise.
    """
    from .ppl import _as_source_and_model

    if isinstance(data, TabularDataResult):
        if for_predict:
            return validate_tabular_result_for_predict(data, known_dim_encodings)
        return data

    source, mname = _as_source_and_model(source_or_model, model)
    payload = extract_tabular_payload(data)
    col_map_json = json.dumps(dict(column_map)) if column_map else None

    native = _try_native_module()
    if (
        for_predict
        and fit_json is not None
        and native is not None
        and hasattr(native, "ppl_bind_tabular_predict")
    ):
        known_json = (
            json.dumps({k: list(v) for k, v in known_dim_encodings.items()})
            if known_dim_encodings
            else None
        )
        raw = native.ppl_bind_tabular_predict(
            fit_json, json.dumps(payload), col_map_json, known_json
        )
        doc = json.loads(raw)
        return TabularDataResult(
            data=json.loads(doc["newdata_json"]),
            dims={k: int(v) for k, v in doc["dims"].items()},
            group_encodings={k: list(v) for k, v in doc.get("group_encodings", {}).items()},
            dim_encodings={k: list(v) for k, v in doc.get("dim_encodings", {}).items()},
            warnings=list(doc.get("warnings", [])),
            n_rows=int(doc["n_rows"]),
            columns=list(doc["columns"]),
        )
    if not for_predict and native is not None and hasattr(native, "ppl_bind_tabular"):
        raw = native.ppl_bind_tabular(json.dumps(payload), source, mname, col_map_json)
        doc = json.loads(raw)
        return TabularDataResult(
            data=json.loads(doc["data_json"]),
            dims={k: int(v) for k, v in doc["dims"].items()},
            group_encodings={k: list(v) for k, v in doc.get("group_encodings", {}).items()},
            dim_encodings={k: list(v) for k, v in doc.get("dim_encodings", {}).items()},
            warnings=list(doc.get("warnings", [])),
            n_rows=int(doc["n_rows"]),
            columns=list(doc["columns"]),
        )

    return _bind_payload_pure_python(
        payload,
        source,
        model_name=mname,
        column_map=column_map,
        known_dim_encodings=known_dim_encodings,
        allow_missing_observed=for_predict,
    )

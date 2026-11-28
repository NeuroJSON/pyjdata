"""@package docstring
Python objects beyond numpy as JData: arrays of other libraries (torch, cupy, jax, PIL, ...),
tables (pandas, polars, pyarrow, any dataframe-interchange or Arrow-stream object), labeled
arrays (xarray, pandas.Series), categoricals, dataclasses and the standard-library types.

Each object is converted ("lowered") to a type JData annotates: an N-D array, a table, a
labeled array, an enumeration, a dict or a list. Nothing is imported to do so -- an object is
recognised by the protocols it provides (__array__, __dlpack__, __dataframe__,
__arrow_c_stream__, ...) or by its class name, so a library is only touched when one of its
objects is passed in.

The class of a converted object is recorded in "_DataInfo_": {"PythonClass": ...}; on load,
decode(..., restore=True) rebuilds it -- but only for the classes known here and those added
with register(): a class named in a file is never imported or constructed by its name.

Copyright (c) 2019-2026 Qianqian Fang <q.fang at neu.edu>
"""

__all__ = ["register", "unregister"]

##====================================================================================
## dependent libraries
##====================================================================================

import sys
import enum
import uuid
import decimal
import datetime
import pathlib
import dataclasses
from collections import OrderedDict
from collections.abc import Mapping, Sequence, Set

import numpy as np

##====================================================================================
## the registry
##====================================================================================

#: the converters added with register(): class name -> (encoder, decoder)
_registry = OrderedDict()


def classname(cls, short=False):
    """A class's name as recorded in "_DataInfo_": "module.QualName", or with short=True the
    top-level package and the class ("pandas.DataFrame" for pandas.core.frame.DataFrame)"""
    mod = getattr(cls, "__module__", "") or ""
    qual = getattr(cls, "__qualname__", cls.__name__)
    if short:
        mod = mod.split(".")[0]
    return (mod + "." + qual) if mod and mod != "builtins" else qual


def _names(cls):
    """The names a class is known by: its full and its short name, for it and its bases"""
    out = []
    for t in getattr(cls, "__mro__", (cls,)):
        if t is object:
            break
        for n in (classname(t), classname(t, True)):
            if n not in out:
                out.append(n)
    return out


def _registered(cls):
    """The registry key a class (or its nearest base) was registered under, or None: its full
    name, its short name, or any "package....Class" with the same top-level package and class
    ("torch.nn.Parameter" for torch.nn.parameter.Parameter)"""
    for t in getattr(cls, "__mro__", (cls,)):
        if t is object:
            break
        full, short = classname(t), classname(t, True)
        for key in (full, short):
            if key in _registry:
                return key
        top, qual = short.split(".")[0], getattr(t, "__qualname__", t.__name__)
        for key in _registry:
            if key.split(".")[0] == top and key.endswith("." + qual):
                return key
    return None


def register(cls, encode=None, decode=None):
    """
    Register how a class is saved and restored.

    Args:
        cls: the class, or its name as a string ("torch.Tensor", "mypkg.Mesh") -- a name
            lets one register a library's class without importing the library.
        encode (callable, optional): obj -> a value JData can store (a numpy array, a dict, a
            list, ...). Without it, the object is converted as usual (its __jdata__,
            dataclass fields, array protocol, ...).
        decode (callable, optional): the decoded value -> the object, used by
            decode(..., restore=True). Without it, a dataclass, an attrs class, a pydantic
            model or a namedtuple is rebuilt from its fields, and a class with a
            __from_jdata__ classmethod by that.

    Examples:
        >>> register("torch.Tensor", decode=lambda a: torch.from_numpy(a))
        >>> register(MyConfig)    # a dataclass: saved by its fields, restored with restore=True
    """
    if isinstance(cls, str):
        name, target = cls, None
    else:
        name, target = classname(cls), cls
    if decode is None and target is not None:
        decode = _fields_decoder(target)
    _registry[name] = (encode, decode)


def unregister(cls):
    """Remove a class added with register()"""
    _registry.pop(cls if isinstance(cls, str) else classname(cls), None)


def _fields_decoder(cls):
    """A decoder rebuilding cls from a dict of its fields"""
    if hasattr(cls, "__from_jdata__"):
        return cls.__from_jdata__
    if hasattr(cls, "model_validate"):  # pydantic 2
        return cls.model_validate

    def build(d):
        if isinstance(d, Mapping):
            return cls(**{k: v for k, v in d.items() if k != "_DataInfo_"})
        return cls(d)

    return build


##====================================================================================
## lowering: an object -> (a value JData stores, the class to record or None)
##====================================================================================

#: the types encode() handles itself
_PLAIN = frozenset(
    [bool, int, float, str, bytes, bytearray, type(None), list, dict, tuple, set, frozenset]
    + [complex, np.ndarray, np.bool_]
    + [np.dtype(c).type for c in np.typecodes["AllInteger"] + np.typecodes["AllFloat"]]
)


def lower(obj, opt=None):
    """
    An object as a value JData can annotate, or None when it needs no conversion.

    Returns:
        None, or a tuple (value, info): value is the converted object (numpy arrays,
        dicts, lists, strings and numbers only), info the dict for "_DataInfo_" (with
        "PythonClass") or None when the class is not worth recording.
    """
    t = type(obj)
    if isinstance(obj, np.ndarray):
        return _numpy_array(obj) if obj.dtype.kind not in "biufc" else None
    if isinstance(obj, np.generic):
        if obj.dtype.kind == "M":
            return (None if np.isnat(obj) else str(np.datetime_as_string(obj))), None
        if obj.dtype.kind == "m":
            return obj.astype("timedelta64[ns]").astype(np.int64) / 1e9, None
        return None
    if t in _PLAIN or isinstance(obj, (bool, int, float, str, bytes, dict, list, set, frozenset)):
        return None
    if isinstance(obj, tuple) and not hasattr(obj, "_asdict"):
        return None
    opt = opt or {}
    names = _names(t)

    # 1. the registry
    if _registry:
        key = _registered(t)
        if key is not None and _registry[key][0] is not None:
            return _registry[key][0](obj), {"PythonClass": key}

    # 2. the object's own __jdata__
    if hasattr(t, "__jdata__"):
        return obj.__jdata__(), {"PythonClass": classname(t)}

    # 3. classes known by name (no import: only an object of the library gets here)
    known = set(names)
    if "scipy.spmatrix" in known or "scipy.sparray" in known or hasattr(obj, "tocoo"):
        return None  # scipy sparse: encode() annotates it
    if "pandas.DataFrame" in known:
        info = {"PythonClass": "pandas.DataFrame"}
        dtypes = _pandas_dtypes(obj)
        if dtypes:
            info["Dtypes"] = dtypes
        return _pandas_table(obj), info
    if "pandas.Series" in known:
        return _pandas_series(obj)
    if "pandas.Categorical" in known:
        return _enum(obj.categories, obj.codes, obj.ordered), {"PythonClass": "pandas.Categorical"}
    if "polars.DataFrame" in known:
        return _polars_table(obj), {"PythonClass": "polars.DataFrame"}
    if "polars.Series" in known:
        return _column(obj.to_numpy()), None
    if "pyarrow.Table" in known or "pyarrow.RecordBatch" in known:
        return _arrow_table(obj), {"PythonClass": "pyarrow.Table"}
    if "pyarrow.ChunkedArray" in known or "pyarrow.Array" in known:
        return _arrow_column(obj), None
    if "xarray.DataArray" in known:
        return _xarray(obj)
    if "xarray.Dataset" in known:
        out = OrderedDict((str(k), obj[k]) for k in obj.data_vars)
        info = {"PythonClass": "xarray.Dataset"}
        if obj.attrs:
            info["Attributes"] = dict(obj.attrs)
        return out, info
    if "torch.Tensor" in known:
        return _torch(obj)
    if "PIL.Image" in known and hasattr(obj, "mode"):
        return np.asarray(obj), {"PythonClass": "PIL.Image", "Mode": obj.mode}

    # 4. the standard library
    if isinstance(obj, enum.Enum):
        # an int/str/float enum is its value (as json writes it), any other its name
        return (obj.value if isinstance(obj, (int, float, str)) else obj.name), None
    if isinstance(obj, (datetime.datetime, datetime.date, datetime.time)):
        return obj.isoformat(), None
    if isinstance(obj, datetime.timedelta):
        return obj.total_seconds(), None
    if isinstance(obj, (decimal.Decimal, uuid.UUID, pathlib.PurePath)):
        return str(obj), None
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        fields = OrderedDict((f.name, getattr(obj, f.name)) for f in dataclasses.fields(obj))
        return fields, {"PythonClass": classname(t)}
    if hasattr(t, "__attrs_attrs__"):
        fields = OrderedDict((a.name, getattr(obj, a.name)) for a in t.__attrs_attrs__)
        return fields, {"PythonClass": classname(t)}
    if hasattr(obj, "model_dump") and hasattr(t, "model_fields"):  # pydantic 2
        return obj.model_dump(), {"PythonClass": classname(t)}
    if isinstance(obj, tuple) and hasattr(obj, "_asdict"):  # namedtuple
        return OrderedDict(obj._asdict()), {"PythonClass": classname(t)}

    # 5. the table and array protocols
    if hasattr(obj, "__arrow_c_stream__") or hasattr(obj, "__dataframe__"):
        table = _protocol_table(obj)
        if table is not None:
            return table, {"PythonClass": classname(t, True)}
    arr = _array(obj)
    if arr is not None:
        return arr, {"PythonClass": classname(t, True)}

    # 6. the other containers
    if isinstance(obj, Mapping):
        return dict(obj), None
    if isinstance(obj, (Sequence, Set)) and not isinstance(obj, (str, bytes, bytearray)):
        return list(obj), None
    return None


def _array(obj):
    """An object providing an array protocol as a numpy array, or None"""
    try:
        if hasattr(obj, "__cuda_array_interface__") and hasattr(obj, "get"):
            return np.asarray(obj.get())  # cupy (and alike): copied to the host
        if (
            hasattr(obj, "__array__")
            or hasattr(obj, "__array_interface__")
            or hasattr(obj, "__array_struct__")
        ):
            arr = np.asarray(obj)
            return None if (arr.dtype == object and arr.ndim == 0) else arr
        if hasattr(obj, "__dlpack__") and hasattr(np, "from_dlpack"):
            return np.from_dlpack(obj)
        if isinstance(obj, memoryview) or _has_buffer(obj):
            return np.asarray(memoryview(obj))
    except (TypeError, ValueError, RuntimeError, BufferError):
        return None
    return None


def _numpy_array(a):
    """A numpy array JData has no array type for: a structured array as a table, strings
    (an enumeration when values repeat), dates as ISO 8601 strings, durations as seconds, and
    an object array by what it holds"""
    k = a.dtype.kind
    if k == "V" and a.dtype.names:
        a = a.ravel()
        cols = [_column(a[n]) if a[n].ndim == 1 else a[n] for n in a.dtype.names]
        return _table(a.dtype.names, cols), {"PythonClass": "numpy.ndarray"}
    if k in "US":
        return _strings(a.astype(str) if k == "S" else a), None
    if k == "M":
        return _datetimes(a), None
    if k == "m":
        return a.astype("timedelta64[ns]").astype(np.float64) / 1e9, None
    if k == "O":
        return _object_array(a), None
    return None


def _strings(a):
    """A string array as nested lists, or an enumeration when few values repeat often"""
    flat = a.ravel().tolist()
    keys = OrderedDict()
    for v in flat:
        keys.setdefault(v, len(keys))
    if len(flat) >= 16 and len(keys) * 4 <= len(flat):
        codes = np.array([keys[v] for v in flat], dtype=np.int64).reshape(a.shape)
        return _enum(list(keys), codes)
    return a.tolist()


def _object_array(a):
    """An object array: numbers as a number array, equal-shaped number arrays stacked into
    one, strings as _strings(), anything else (ragged, mixed) as nested lists of its elements,
    each converted on its own -- the form jsonlab gives a MATLAB cell array"""
    flat = a.ravel().tolist()
    if not flat:
        return a.tolist()
    if all(isinstance(v, (bool, np.bool_)) for v in flat):
        return np.array(flat, dtype=bool).reshape(a.shape)
    if all(
        isinstance(v, (int, float, complex, np.number)) and not isinstance(v, bool) for v in flat
    ):
        out = np.array(flat)
        if out.dtype.kind in "iufc":
            return out.reshape(a.shape)
    if all(isinstance(v, np.ndarray) and v.dtype.kind in "biufc" for v in flat):
        if all(v.shape == flat[0].shape for v in flat):
            return np.stack(flat).reshape(a.shape + flat[0].shape)
    if all(isinstance(v, str) for v in flat):
        return _strings(np.array(flat, dtype=object).reshape(a.shape))
    return a.tolist()


def _has_buffer(obj):
    """Whether an object (array.array, mmap, ...) provides the buffer protocol"""
    try:
        memoryview(obj)
        return True
    except TypeError:
        return False


def _torch(t):
    """A torch tensor as a numpy array: detached, on the CPU; bfloat16 and the float8 types,
    which numpy lacks, as float32 (the original type recorded)"""
    info = {"PythonClass": "torch.Tensor"}
    t = t.detach()
    if t.device.type != "cpu":
        info["Device"] = str(t.device)
        t = t.cpu()
    dt = str(t.dtype).replace("torch.", "")
    if dt == "bfloat16" or dt.startswith("float8"):
        info["PythonDtype"] = dt
        t = t.float()
    if t.is_conj():
        t = t.resolve_conj()
    return t.numpy(), info


##====================================================================================
## columns, enumerations and tables
##====================================================================================


def _enum(categories, codes, ordered=False):
    """A categorical as a JData enumeration: 1-based codes, 0 for a missing value"""
    out = OrderedDict()
    out["_EnumKey_"] = [_scalar(c) for c in np.asarray(categories).tolist()]
    codes = np.asarray(codes)
    n = len(out["_EnumKey_"])
    ctype = np.uint8 if n < 255 else (np.uint16 if n < 65535 else np.uint32)
    out["_EnumValue_"] = (codes.astype(np.int64) + 1).astype(ctype)
    if ordered:
        out["_EnumOrdered_"] = True
    return out


def _scalar(v):
    """A numpy or pandas scalar as a plain Python one"""
    if isinstance(v, np.generic):
        return v.item()
    if isinstance(v, (datetime.datetime, datetime.date, datetime.time)):
        return v.isoformat()
    return v


def _column(a):
    """A 1-D numpy array as a column JData stores: a number array as is, dates as ISO 8601
    strings, durations as seconds, the rest as a list"""
    a = np.asarray(a)
    k = a.dtype.kind
    if k in "biufc":
        return a
    if k == "M":
        return _datetimes(a)
    if k == "m":
        return a.astype("timedelta64[ns]").astype(np.float64) / 1e9
    return [_scalar(v) for v in a.tolist()] if k == "O" else a.tolist()


def _datetimes(a):
    """A datetime64 array as nested lists of ISO 8601 strings (None for NaT)"""
    s = np.datetime_as_string(a)
    out = np.where(np.isnat(a), None, s).astype(object)
    return out.tolist()


def _table(names, columns, rows=None, index=None):
    """A table in JData's structure-of-arrays form: {"_TableData_": {name: column}}, with the
    row labels in "_TableRows_" and the index columns in "_TableIndex_" """
    data = OrderedDict()
    for n, c in zip(names, columns):
        n = str(n)
        while n in data:  # duplicate column names stay apart
            n = n + "_"
        data[n] = c
    out = OrderedDict([("_TableData_", data)])
    if rows is not None:
        out["_TableRows_"] = rows
    if index:
        out["_TableIndex_"] = index[0] if len(index) == 1 else list(index)
    return out


def records(table):
    """A table from _table() in the row form jsonlab turns into a MATLAB table:
    _TableCols_, _TableRows_ and _TableRecords_, a list of rows (an enumeration column by its
    values)"""
    data = table["_TableData_"]
    cols = []
    for c in data.values():
        if _is_enum(c):
            keys = [None] + list(c["_EnumKey_"])
            c = [keys[int(i)] for i in np.asarray(c["_EnumValue_"]).ravel()]
        cols.append(c)
    out = OrderedDict([("_TableCols_", list(data.keys()))])
    rows = table.get("_TableRows_")
    out["_TableRows_"] = rows if rows is not None else []
    # rows of plain values: jsonlab builds the table from _TableRecords_ before it decodes the
    # annotated arrays in it
    cols = [c.tolist() if isinstance(c, np.ndarray) else list(c) for c in cols]
    n = max([len(c) for c in cols] or [0])
    out["_TableRecords_"] = [[c[i] for c in cols] for i in range(n)]
    if "_TableIndex_" in table:
        out["_TableIndex_"] = table["_TableIndex_"]
    return out


def _pandas_column(s):
    """A pandas column (Series) as a JData column"""
    dt = s.dtype
    if getattr(dt, "name", "") == "category":
        return _enum(s.cat.categories, s.cat.codes.to_numpy(), s.cat.ordered)
    if getattr(dt, "kind", "O") == "M" or str(dt).startswith("datetime64"):
        if getattr(dt, "tz", None) is not None:
            return [None if v is None or v != v else v.isoformat() for v in s.tolist()]
        return _datetimes(s.to_numpy())
    if hasattr(dt, "na_value") and getattr(dt, "kind", "O") in "biuf":  # a nullable type
        if not s.hasnans:
            return s.to_numpy(dtype=dt.numpy_dtype)
        if dt.kind != "b":  # numbers with missing values: float64 with NaN
            return s.to_numpy(dtype=np.float64, na_value=np.nan)
    if isinstance(s.dtype, np.dtype) and s.dtype.kind in "biufcMm":
        return _column(s.to_numpy())
    # objects and strings: a missing value (None, NaN, pd.NA, NaT) as None
    return [None if m else _scalar(v) for v, m in zip(s.tolist(), s.isna().tolist())]


def _pandas_table(df):
    """A pandas DataFrame as a table: a named index (or MultiIndex) as index columns, an
    unnamed one other than 0..n-1 as row labels"""
    idx = df.index
    names, rows, index = [], None, None
    if any(n is not None for n in idx.names):
        index = [str(n) if n is not None else "level_%d" % i for i, n in enumerate(idx.names)]
        df = df.reset_index()
        df.columns = index + [c for c in df.columns[len(index) :]]
    elif not (type(idx).__name__ == "RangeIndex" and idx.start == 0 and idx.step == 1):
        rows = _column(idx.to_numpy())
    cols = [_pandas_column(df.iloc[:, i]) for i in range(df.shape[1])]
    names = [str(c) for c in df.columns]
    return _table(names, cols, rows, index)


def _pandas_dtypes(df):
    """The column types a table's JSON form loses: dates, durations, nullable numbers"""
    out = OrderedDict()
    frame = df.reset_index() if any(n is not None for n in df.index.names) else df
    for i, c in enumerate(frame.columns):
        dt = frame.iloc[:, i].dtype
        if str(dt) != "category" and (not isinstance(dt, np.dtype) or dt.kind in "Mm"):
            out[str(c)] = str(dt)
    return out


def _pandas_series(s):
    """A pandas Series: a categorical as an enumeration, numbers as an array labeled by the
    index (unless it is 0..n-1), the rest as a list"""
    info = {"PythonClass": "pandas.Series"}
    if s.name is not None:
        info["Name"] = _scalar(s.name)
    col = _pandas_column(s)
    if isinstance(col, dict):
        return col, info
    if not isinstance(col, np.ndarray):
        return col, None
    idx = s.index
    if type(idx).__name__ == "RangeIndex" and idx.start == 0 and idx.step == 1:
        return col, info
    return _labeled(col, [idx.name or ""], [_coord(idx.to_numpy())]), info


def _polars_table(df):
    """A polars DataFrame as a table"""
    cols = []
    for s in df.get_columns():
        dt = str(s.dtype)
        if dt.startswith("Categorical") or dt.startswith("Enum"):
            # the codes from the values: polars has changed how it exposes its categories;
            # an Enum keeps its fixed category order, a Categorical the order of appearance
            vals = s.cast(str).to_list()
            # (only an Enum has a fixed list, a Series; a Categorical's .categories is, from
            # polars 1.32, a registry whose __getitem__ answers every index: list() never ends)
            fixed = getattr(s.dtype, "categories", None) if dt.startswith("Enum") else None
            fixed = fixed.to_list() if hasattr(fixed, "to_list") else []
            keys = OrderedDict((k, i) for i, k in enumerate(fixed))
            codes = [-1 if v is None else keys.setdefault(v, len(keys)) for v in vals]
            cols.append(_enum(list(keys), np.array(codes, dtype=np.int64)))
        elif s.null_count() and np.asarray(s.drop_nulls().to_numpy()).dtype.kind in "iuf":
            # numbers with missing values: float64 with NaN
            cols.append(np.array(s.to_list(), dtype=np.float64))
        else:
            cols.append(_column(s.to_numpy()))
    return _table(df.columns, cols)


def _arrow_column(c):
    """A pyarrow Array/ChunkedArray as a JData column"""
    if hasattr(c, "combine_chunks"):  # (a ChunkedArray's to_numpy() took no options before 13)
        c = c.combine_chunks()
    t = str(c.type)
    if t.startswith("dictionary"):
        codes = np.asarray(c.indices.fill_null(-1).to_numpy(zero_copy_only=False))
        return _enum(c.dictionary.to_numpy(zero_copy_only=False), codes, c.type.ordered)
    if c.null_count and (t.startswith("int") or t.startswith("uint") or t.startswith("float")):
        return c.cast("float64").to_numpy(zero_copy_only=False)
    return _column(c.to_numpy(zero_copy_only=False))


def _arrow_table(t):
    """A pyarrow Table/RecordBatch as a table"""
    return _table(t.schema.names, [_arrow_column(t.column(i)) for i in range(t.num_columns)])


def _protocol_table(obj):
    """Any object providing the Arrow C stream or the dataframe interchange protocol (duckdb,
    modin, vaex, ...) as a table, through pyarrow or pandas, or None when neither imports"""
    try:
        import pyarrow as pa

        if hasattr(obj, "__arrow_c_stream__"):
            return _arrow_table(pa.table(obj))
        import pyarrow.interchange

        return _arrow_table(pyarrow.interchange.from_dataframe(obj))
    except ImportError:
        pass
    try:
        import pandas.api.interchange

        return _pandas_table(pandas.api.interchange.from_dataframe(obj))
    except (ImportError, AttributeError):
        return None


##====================================================================================
## labeled arrays
##====================================================================================


def _coord(v):
    """A coordinate vector: numbers as an array, dates as ISO 8601 strings, the rest as a list
    (written in full: JData's compact "range" form is read here, but jsonlab up to 2.9.8 cannot
    read a 1-D one)"""
    return _column(np.asarray(v))


def _labeled(values, labels, coords=None, units=None):
    """An array with its dimension names (_ArrayLabel_), coordinates (_ArrayCoords_) and
    units (_ArrayUnits_), as a marker the encoder fills in"""
    out = _Labeled()
    out.values = values
    out.labels = [str(x) for x in labels]
    out.coords = coords
    out.units = units
    return out


class _Labeled(object):
    """An array and its labels, between lower() and encode()"""

    __slots__ = ("values", "labels", "coords", "units")


def _xarray(da):
    """An xarray DataArray: the values, the dimension names, the coordinates of each dimension
    (a range 0..n-1 for one without), their units, and the name, attributes and the other
    coordinates in "_DataInfo_" """
    info = {"PythonClass": "xarray.DataArray"}
    if da.name is not None:
        info["Name"] = _scalar(da.name)
    if da.attrs:
        info["Attributes"] = dict(da.attrs)
    coords, units, have = [], [], False
    for dim, n in zip(da.dims, da.shape):
        if dim in da.coords:
            c = da.coords[dim]
            coords.append(_coord(c.values))
            units.append(str(c.attrs.get("units", "")))
            have = True
        else:
            coords.append(_coord(np.arange(n)))
            units.append("")
    aux = OrderedDict()
    for name in da.coords:
        if name not in da.dims:
            c = da.coords[name]
            aux[str(name)] = OrderedDict([("dims", [str(d) for d in c.dims]), ("data", c.values)])
    if aux:
        info["Coordinates"] = aux
    values = np.asarray(da.values)
    if values.dtype.kind not in "biufc":
        # strings, dates, objects: as numpy arrays of them are (no labels: not an N-D array)
        low = _numpy_array(values)
        return (low[0] if low else values.tolist()), info
    return (
        _labeled(values, da.dims, coords if have else None, units if any(units) else None),
        info,
    )


##====================================================================================
## restoring: decode(..., restore=True)
##====================================================================================


def _restore_torch(arr, raw, info):
    import torch

    t = torch.from_numpy(np.ascontiguousarray(arr))
    dt = info.get("PythonDtype")
    if dt:
        t = t.to(getattr(torch, dt))
    return t


def _restore_pil(arr, raw, info):
    from PIL import Image

    img = Image.fromarray(np.ascontiguousarray(arr))
    mode = info.get("Mode")
    return img.convert(mode) if mode and img.mode != mode else img


def _raw_column(raw, name):
    """A table column as stored (before decoding), or None"""
    data = raw.get("_TableData_") if isinstance(raw, Mapping) else None
    return data.get(name) if isinstance(data, Mapping) else None


def _is_enum(c):
    return isinstance(c, Mapping) and "_EnumKey_" in c and "_EnumValue_" in c


def _restore_pandas_table(cols, raw, info):
    import pandas as pd

    data = OrderedDict()
    for name, col in cols.items():
        rc = _raw_column(raw, name)
        if _is_enum(rc):
            from .jdata import decode

            keys = decode(rc["_EnumKey_"])
            codes = np.asarray(decode(rc["_EnumValue_"])).astype(np.int64) - 1
            col = pd.Categorical.from_codes(
                codes, categories=list(keys), ordered=bool(rc.get("_EnumOrdered_", False))
            )
        data[name] = col
    df = pd.DataFrame(data)
    for name, dt in (info.get("Dtypes") or {}).items():
        if name not in df.columns:
            continue
        try:
            if dt.startswith("datetime64"):
                col = pd.to_datetime(df[name], utc="," in dt)
                df[name] = col.dt.tz_convert(dt.split(",")[1].strip(" ]")) if "," in dt else col
            elif dt.startswith("timedelta64"):
                df[name] = pd.to_timedelta(df[name], unit="s")
            else:
                df[name] = df[name].astype(dt)
        except (TypeError, ValueError):
            pass
    rows = raw.get("_TableRows_") if isinstance(raw, Mapping) else None
    if rows is not None and len(rows) == len(df):
        df.index = list(np.asarray(rows).tolist()) if not isinstance(rows, list) else rows
    index = raw.get("_TableIndex_") if isinstance(raw, Mapping) else None
    if index:
        df = df.set_index(index if isinstance(index, list) else [index])
    return df


def _restore_polars(cols, raw, info):
    import polars as pl

    return pl.DataFrame(OrderedDict((k, v) for k, v in cols.items()))


def _restore_arrow(cols, raw, info):
    import pyarrow as pa

    arrays = OrderedDict()
    for name, col in cols.items():
        a = pa.array(col)
        if _is_enum(_raw_column(raw, name)):
            a = a.dictionary_encode()
        arrays[name] = a
    return pa.table(arrays)


def _restore_series(val, raw, info):
    import pandas as pd

    name = info.get("Name")
    if isinstance(val, Mapping) and "values" in val:  # a labeled array
        idx = val["coords"][0] if val.get("coords") else None
        s = pd.Series(val["values"], index=idx, name=name)
        if val["labels"] and val["labels"][0]:
            s.index.name = val["labels"][0]
        return s
    if _is_enum(raw):
        return pd.Series(_restore_categorical(val, raw, info), name=name)
    return pd.Series(val, name=name)


def _restore_categorical(val, raw, info):
    import pandas as pd
    from .jdata import decode

    codes = np.asarray(decode(raw["_EnumValue_"])).astype(np.int64) - 1
    return pd.Categorical.from_codes(
        codes, categories=list(decode(raw["_EnumKey_"])), ordered=bool(raw.get("_EnumOrdered_"))
    )


def _restore_dataarray(val, raw, info):
    import xarray as xr

    if isinstance(val, Mapping) and "values" in val:
        coords = None
        if val.get("coords"):
            coords = OrderedDict(
                (d, np.asarray(c)) for d, c in zip(val["labels"], val["coords"]) if d
            )
        da = xr.DataArray(val["values"], dims=val["labels"] or None, coords=coords)
        for d, u in zip(val["labels"], val.get("units") or []):
            if u and d in da.coords:
                da.coords[d].attrs["units"] = u
    else:
        da = xr.DataArray(np.asarray(val))
    if info.get("Name") is not None:
        da.name = info["Name"]
    da.attrs.update(info.get("Attributes") or {})
    for name, c in (info.get("Coordinates") or {}).items():
        da = da.assign_coords({name: (tuple(c["dims"]), np.asarray(c["data"]))})
    return da


def _restore_dataset(val, raw, info):
    import xarray as xr

    ds = xr.Dataset(OrderedDict((k, v) for k, v in val.items() if k != "_DataInfo_"))
    ds.attrs.update(info.get("Attributes") or {})
    return ds


def _restore_structured(cols, raw, info):
    arrays = [np.asarray(c) for c in cols.values()]
    return np.rec.fromarrays(arrays, names=list(cols.keys())).view(np.ndarray)


#: how the classes known here are rebuilt: name -> f(decoded value, raw dict, info)
_RESTORE = {
    "torch.Tensor": _restore_torch,
    "PIL.Image": _restore_pil,
    "pandas.DataFrame": _restore_pandas_table,
    "pandas.Series": _restore_series,
    "pandas.Categorical": _restore_categorical,
    "polars.DataFrame": _restore_polars,
    "pyarrow.Table": _restore_arrow,
    "xarray.DataArray": _restore_dataarray,
    "xarray.Dataset": _restore_dataset,
    "numpy.ndarray": _restore_structured,
}


def restore(value, raw, opt=None):
    """
    The object a decoded value was saved from, for decode(..., restore=True).

    Args:
        value: the decoded value (a numpy array, a column dict for a table, a dict, ...);
            a labeled array arrives as {"values", "labels", "coords", "units"}.
        raw: the annotated dict it was decoded from (with "_DataInfo_").
        opt: the decode options.

    Returns:
        The rebuilt object; or, for a class neither known here nor registered (or whose
        library is missing), the value as decoded -- a labeled array as its values, or as an
        xarray.DataArray when xarray imports, a table as its column dict, or as a pandas
        DataFrame when pandas imports.
    """
    info = raw.get("_DataInfo_") if isinstance(raw, Mapping) else None
    info = info if isinstance(info, Mapping) else {}
    name = info.get("PythonClass")
    if name in _registry and _registry[name][1] is not None:
        if isinstance(value, Mapping) and "_DataInfo_" in value:
            value = OrderedDict((k, v) for k, v in value.items() if k != "_DataInfo_")
        return _registry[name][1](value)
    fn = _RESTORE.get(name)
    if fn is None:
        # no class recorded (e.g. written by jsonlab): a labeled array as xarray, a table as
        # pandas, when they import
        if isinstance(value, _LabeledValue):
            fn = _restore_dataarray
        elif isinstance(value, _TableValue):
            fn = _restore_pandas_table
        else:
            return value
    try:
        return fn(value, raw, info)
    except ImportError:
        return _plain(value)


def _plain(value):
    """A decoded value without its markers"""
    if isinstance(value, _LabeledValue):
        return value["values"]
    if isinstance(value, _TableValue):
        return OrderedDict(value)
    return value


class _LabeledValue(dict):
    """A decoded labeled array before restore(): values, labels, coords, units"""


class _TableValue(OrderedDict):
    """A decoded table before restore(): its columns"""

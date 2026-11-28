"""Python objects beyond numpy as JData (jdata.jtypes): arrays of other libraries, tables,
labeled arrays, categoricals, dataclasses, the standard-library types, numpy object/string/
structured/datetime arrays, and decode(..., restore=True)"""

import array
import collections
import dataclasses
import datetime
import decimal
import enum
import json
import os
import pathlib
import shutil
import sys
import tempfile
import types
import unittest
import uuid
from collections import OrderedDict, namedtuple

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import jdata as jd
from jdata import jtypes


def _have(name):
    try:
        __import__(name)
        return True
    except ImportError:
        return False


HAVE_PANDAS = _have("pandas")
HAVE_XARRAY = _have("xarray") and HAVE_PANDAS
HAVE_TORCH = _have("torch")
HAVE_POLARS = _have("polars")
HAVE_ARROW = _have("pyarrow")
HAVE_PIL = _have("PIL")


def text(x, **kw):
    """encode() through JSON text and back, as savet/loadt would"""
    return json.loads(json.dumps(jd.encode(x, **kw), default=jd.jsonfilter))


def roundtrip(x, restore=True, **kw):
    return jd.decode(text(x, **kw), restore=restore)


@dataclasses.dataclass
class Config:
    n: int
    w: np.ndarray
    label: str = "x"


Point = namedtuple("Point", ["x", "y"])


class Color(enum.Enum):
    RED = 1
    BLUE = 2


class Level(enum.IntEnum):
    LOW = 1


class Mesh(object):
    def __init__(self, node, face):
        self.node, self.face = node, face

    def __jdata__(self):
        return {"node": self.node, "face": self.face}

    @classmethod
    def __from_jdata__(cls, d):
        return cls(d["node"], d["face"])


class Opaque(object):
    pass


class WithArray(object):
    """An object providing only __array__"""

    def __init__(self, a):
        self.a = a

    def __array__(self, dtype=None, copy=None):
        return np.asarray(self.a, dtype=dtype)


class WithDLPack(object):
    """An object providing only __dlpack__ (as a GPU array library might)"""

    def __init__(self, a):
        self.a = a

    def __dlpack__(self, **kw):
        return self.a.__dlpack__(**kw)

    def __dlpack_device__(self):
        return self.a.__dlpack_device__()


class FakeCupy(object):
    """__cuda_array_interface__ and get(), as cupy arrays have"""

    __cuda_array_interface__ = {}

    def __init__(self, a):
        self.a = a

    def get(self):
        return self.a


class TestStandardTypes(unittest.TestCase):
    def tearDown(self):
        for c in (Config, Point, "fake.Thing"):
            jd.unregister(c)

    def test_dataclass(self):
        c = Config(3, np.arange(3.0))
        e = jd.encode(c)
        self.assertEqual(e["_DataInfo_"]["PythonClass"], jtypes.classname(Config))
        self.assertEqual(e["n"], 3)
        self.assertEqual(e["w"]["_ArraySize_"], [3])
        # not registered: a dict, the class never constructed from the name in the file
        d = roundtrip(c)
        self.assertIsInstance(d, dict)
        self.assertEqual(d["label"], "x")
        jd.register(Config)
        back = roundtrip(c)
        self.assertIsInstance(back, Config)
        self.assertEqual(back.n, 3)
        self.assertEqual(back.w.tolist(), [0.0, 1.0, 2.0])
        # without restore: a dict, _DataInfo_ kept as metadata
        self.assertIn("_DataInfo_", roundtrip(c, restore=False))

    def test_namedtuple_and_typeinfo(self):
        e = jd.encode(Point(1, 2))
        self.assertEqual(list(e.keys()), ["_DataInfo_", "x", "y"])
        self.assertEqual(jd.encode(Point(1, 2), typeinfo=False), {"x": 1, "y": 2})
        jd.register(Point)
        self.assertEqual(roundtrip(Point(1, 2)), Point(1, 2))
        # a plain tuple stays a list
        self.assertEqual(jd.encode((1, 2)), [1, 2])

    def test_jdata_hook(self):
        m = Mesh(np.eye(2), [[1, 2, 3]])
        e = jd.encode(m)
        self.assertEqual(e["_DataInfo_"]["PythonClass"], jtypes.classname(Mesh))
        self.assertEqual(e["node"]["_ArraySize_"], [2, 2])
        self.assertIsInstance(roundtrip(m), dict)
        jd.register(Mesh)  # its __from_jdata__ rebuilds it
        back = roundtrip(m)
        self.assertIsInstance(back, Mesh)
        self.assertEqual(back.node.tolist(), [[1.0, 0.0], [0.0, 1.0]])
        jd.unregister(Mesh)

    def test_register_by_name(self):
        Thing = type("Thing", (object,), {"__module__": "fake"})
        jd.register("fake.Thing", encode=lambda t: {"v": 7}, decode=lambda d: ("rebuilt", d["v"]))
        e = jd.encode(Thing())
        self.assertEqual(e, {"_DataInfo_": {"PythonClass": "fake.Thing"}, "v": 7})
        self.assertEqual(roundtrip(Thing()), ("rebuilt", 7))
        jd.unregister("fake.Thing")
        # unregistered: not converted, and so passed through
        self.assertIsInstance(jd.encode(Thing()), Thing)
        # registered by its public path, the class living in a submodule
        Deep = type("Deep", (object,), {"__module__": "fakepkg._impl.mod"})
        jd.register("fakepkg.sub.Deep", encode=lambda t: np.zeros(1))
        try:
            self.assertEqual(jd.encode(Deep())["_DataInfo_"]["PythonClass"], "fakepkg.sub.Deep")
        finally:
            jd.unregister("fakepkg.sub.Deep")

    def test_scalars(self):
        tz = datetime.timezone(datetime.timedelta(hours=-5))
        vals = [
            Color.RED,
            Level.LOW,
            datetime.datetime(2024, 1, 2, 3, 4, 5, tzinfo=tz),
            datetime.date(2024, 1, 2),
            datetime.time(1, 2),
            datetime.timedelta(seconds=90),
            decimal.Decimal("1.10"),
            uuid.UUID(int=1),
            pathlib.PurePosixPath("/a/b"),
            np.datetime64("2024-01-02T03:04"),
            np.datetime64("NaT"),
            np.timedelta64(3, "s"),
        ]
        self.assertEqual(
            text(vals),
            [
                "RED",
                1,
                "2024-01-02T03:04:05-05:00",
                "2024-01-02",
                "01:02:00",
                90.0,
                "1.10",
                "00000000-0000-0000-0000-000000000001",
                "/a/b",
                "2024-01-02T03:04",
                None,
                3.0,
            ],
        )

    def test_containers(self):
        self.assertEqual(text(types.MappingProxyType({"a": 1})), {"a": 1})
        self.assertEqual(text(collections.deque([1, 2])), [1, 2])
        self.assertEqual(text(range(3)), [0, 1, 2])
        self.assertEqual(text(collections.UserDict({"a": [1]})), {"a": [1]})
        # dict and list subclasses stay as they were
        od = OrderedDict([("b", 1), ("a", 2)])
        self.assertEqual(list(jd.encode(od).keys()), ["b", "a"])
        # an object nothing knows passes through unchanged
        o = Opaque()
        self.assertIs(jd.encode(o), o)

    def test_array_protocols(self):
        a = np.arange(6, dtype=np.int16).reshape(2, 3)
        for obj in (WithArray(a), FakeCupy(a), memoryview(a)):
            e = jd.encode(obj)
            self.assertEqual(e["_ArrayType_"], "int16")
            self.assertEqual(e["_ArraySize_"], [2, 3])
            self.assertEqual(jd.decode(e).tolist(), a.tolist())
        e = jd.encode(array.array("d", [1.5, 2.5]))
        self.assertEqual((e["_ArrayType_"], e["_ArraySize_"]), ("double", [2]))
        self.assertEqual(e["_DataInfo_"]["PythonClass"], "array.array")
        if hasattr(np, "from_dlpack") and hasattr(a, "__dlpack__"):
            self.assertEqual(jd.decode(jd.encode(WithDLPack(a))).tolist(), a.tolist())
        # an object whose __array__ gives a 0-d object array is not an array
        self.assertIsInstance(jd.encode(WithArray(Opaque())), WithArray)
        # restoring a recorded class nothing knows: the array as decoded
        self.assertIsInstance(roundtrip(WithArray(a)), np.ndarray)

    def test_fake_torch(self):
        # the torch path by class name, without torch
        class FakeDevice(object):
            type = "cuda"

            def __str__(self):
                return "cuda:0"

        class Tensor(object):
            __module__ = "torch"
            __qualname__ = "Tensor"

            def __init__(self, a, dtype="torch.float32"):
                self.a, self.dtype, self.device = a, dtype, FakeDevice()

            def detach(self):
                return self

            def cpu(self):
                t = Tensor(self.a, self.dtype)
                t.device = types.SimpleNamespace(type="cpu")
                return t

            def float(self):
                return Tensor(self.a.astype(np.float32), "torch.float32")

            def is_conj(self):
                return False

            def numpy(self):
                return self.a

        e = jd.encode(Tensor(np.ones(2, np.float32), "torch.bfloat16"))
        self.assertEqual(
            e["_DataInfo_"],
            {"PythonClass": "torch.Tensor", "Device": "cuda:0", "PythonDtype": "bfloat16"},
        )
        self.assertEqual(e["_ArrayType_"], "single")


class TestRestoreFallbacks(unittest.TestCase):
    def test_registered_value_and_missing_library(self):
        class Wrap(object):
            def __init__(self, v):
                self.v = v

        jd.register(Wrap, encode=lambda w: np.array([w.v]))
        try:
            back = roundtrip(Wrap(5))
            self.assertIsInstance(back, Wrap)
            self.assertEqual(back.v.tolist(), [5])
        finally:
            jd.unregister(Wrap)
        jd.register("fake.NoDecoder", encode=None, decode=None)
        e = {"_DataInfo_": {"PythonClass": "fake.NoDecoder"}, "a": 1}
        self.assertEqual(jd.decode(e, restore=True)["a"], 1)
        jd.unregister("fake.NoDecoder")
        # a known class whose library does not import: the value as decoded
        saved = {k: sys.modules.get(k) for k in ("xarray", "polars")}
        sys.modules["xarray"] = None
        sys.modules["polars"] = None
        try:
            lab = {
                "_ArrayType_": "uint8",
                "_ArraySize_": [2],
                "_ArrayData_": [1, 2],
                "_ArrayLabel_": ["x"],
            }
            self.assertEqual(jd.decode(lab, restore=True).tolist(), [1, 2])
            tab = {"_DataInfo_": {"PythonClass": "polars.DataFrame"}, "_TableData_": {"a": [1, 2]}}
            self.assertEqual(jd.decode(tab, restore=True)["a"].tolist(), [1, 2])
        finally:
            for k, v in saved.items():
                if v is None:
                    sys.modules.pop(k, None)
                else:
                    sys.modules[k] = v


class TestNumpyArrays(unittest.TestCase):
    def test_object_arrays(self):
        o = np.array([1, 2.5, 3], dtype=object)
        self.assertEqual(jd.encode(o)["_ArrayType_"], "double")
        self.assertEqual(jd.encode(np.array([True, False], dtype=object))["_ArrayType_"], "logical")
        same = np.empty(2, dtype=object)
        same[:] = [np.ones(3), np.zeros(3)]
        self.assertEqual(jd.encode(same)["_ArraySize_"], [2, 3])
        ragged = np.empty((2, 2), dtype=object)
        ragged[:] = [[np.ones(2), "x"], [None, {"k": np.zeros(1)}]]
        e = text(ragged)
        self.assertEqual(e[0][1], "x")
        self.assertIsNone(e[1][0])
        self.assertEqual(e[1][1]["k"]["_ArraySize_"], [1])
        back = jd.decode(e)
        self.assertEqual(back[0][0].tolist(), [1.0, 1.0])
        self.assertEqual(jd.encode(np.array([], dtype=object)), [])
        self.assertEqual(jd.encode(np.array([1, "a"], dtype=object)), [1, "a"])
        self.assertEqual(jd.encode(np.array(["a", "b"], dtype=object)), ["a", "b"])

    def test_string_arrays(self):
        self.assertEqual(jd.encode(np.array([["a", "bb"], ["c", "d"]])), [["a", "bb"], ["c", "d"]])
        self.assertEqual(jd.encode(np.array([b"a", b"b"])), ["a", "b"])
        rep = np.array(["lo", "hi"] * 10).reshape(4, 5)
        e = jd.encode(rep)
        self.assertEqual(e["_EnumKey_"], ["lo", "hi"])
        self.assertEqual(jd.decode(text(rep)), rep.tolist())

    def test_datetime_arrays(self):
        a = np.array(["2024-01-01T00:00", "NaT"], dtype="datetime64[m]")
        self.assertEqual(jd.encode(a), ["2024-01-01T00:00", None])
        d = np.array([1500, 2000], dtype="timedelta64[ms]")
        self.assertEqual(jd.decode(jd.encode(d)).tolist(), [1.5, 2.0])

    def test_structured_array(self):
        st = np.array([(1, 2.5, "a"), (3, 4.5, "b")], dtype=[("i", "i4"), ("f", "f8"), ("s", "U2")])
        e = text(st)
        self.assertEqual(e["_DataInfo_"]["PythonClass"], "numpy.ndarray")
        self.assertEqual(list(e["_TableData_"].keys()), ["i", "f", "s"])
        cols = jd.decode(e)
        self.assertEqual(cols["i"].tolist(), [1, 3])
        self.assertEqual(cols["s"], ["a", "b"])
        back = jd.decode(e, restore=True)
        self.assertEqual(back.dtype.names, ("i", "f", "s"))
        self.assertEqual(back["f"].tolist(), [2.5, 4.5])
        # a field holding a sub-array is kept as an array
        sub = np.zeros(2, dtype=[("v", "f4", (3,))])
        self.assertEqual(jd.encode(sub)["_TableData_"]["v"]["_ArraySize_"], [2, 3])


class TestDecodeTables(unittest.TestCase):
    """Tables as other writers (jsonlab) store them"""

    def test_records_rows(self):
        t = {
            "_TableCols_": ["name", {"DataName": "age", "DataType": "uint8"}, ""],
            "_TableRows_": [],
            "_TableRecords_": [["a", 1, True], ["b", 2, False]],
        }
        cols = jd.decode(t)
        self.assertEqual(list(cols.keys()), ["name", "age", "Var3"])
        self.assertEqual(cols["age"].tolist(), [1, 2])
        self.assertEqual(cols["Var3"].dtype, bool)
        ragged = jd.decode({"_TableCols_": "a", "_TableRecords_": [[1], [2, 3], 4]})
        self.assertEqual(ragged["Var2"], [None, 3, None])

    def test_records_arrays(self):
        num = {"_TableCols_": ["x", "y"], "_TableRecords_": np.array([[1, 2], [3, 4]])}
        self.assertEqual(jd.decode(num)["y"].tolist(), [2, 4])
        one = jd.decode({"_TableRecords_": np.array(5)})
        self.assertEqual(one["Var1"].tolist(), [5])
        st = np.array([(1, 2.0)], dtype=[("a", "i4"), ("b", "f8")])
        self.assertEqual(list(jd.decode({"_TableRecords_": st}).keys()), ["a", "b"])

    def test_array_of_structures(self):
        aos = {"_TableData_": [{"a": 1, "b": "x"}, {"a": 2, "c": 3.5}]}
        cols = jd.decode(aos)
        self.assertEqual(cols["a"].tolist(), [1, 2])
        self.assertEqual(cols["c"], [None, 3.5])
        self.assertEqual(jd.decode({"_TableData_": {"a": 1}})["a"], 1)

    def test_range(self):
        r = {
            "_ArrayType_": "double",
            "_ArraySize_": [5],
            "_ArrayShape_": "range",
            "_ArrayData_": [0, 1],
        }
        self.assertEqual(jd.decode(r).tolist(), [0.0, 0.25, 0.5, 0.75, 1.0])
        r = {
            "_ArrayType_": "int32",
            "_ArraySize_": [3],
            "_ArrayShape_": "range",
            "_ArrayData_": [10, 20],
        }
        self.assertEqual(jd.decode(r).tolist(), [10, 15, 20])
        self.assertEqual(jd.decode(r).dtype, np.int32)

    def test_labels_without_restore(self):
        a = {
            "_ArrayType_": "double",
            "_ArraySize_": [2],
            "_ArrayData_": [1, 2],
            "_ArrayLabel_": ["x"],
            "_ArrayCoords_": [[10, 20]],
            "_ArrayUnits_": "mm",
        }
        self.assertEqual(jd.decode(a).tolist(), [1.0, 2.0])
        out = jd.decode(a, restore=True)
        if HAVE_XARRAY:
            self.assertEqual(out.dims, ("x",))
            self.assertEqual(out.coords["x"].attrs["units"], "mm")
        else:
            self.assertEqual(out.tolist(), [1.0, 2.0])


@unittest.skipUnless(HAVE_PANDAS, "pandas is not installed")
class TestPandas(unittest.TestCase):
    def frame(self):
        import pandas as pd

        return pd.DataFrame(
            {
                "name": ["a", "b", None],
                "age": np.array([1, 2, 3], dtype=np.int16),
                "h": [1.5, np.nan, 2.5],
                "sex": pd.Categorical(["M", "F", "M"], categories=["F", "M"], ordered=True),
                "t": pd.to_datetime(["2024-01-01", None, "2024-01-03"]),
                "z": pd.to_datetime(["2024-01-01 10:00"] * 3).tz_localize("UTC"),
                "d": pd.to_timedelta([1.5, 2, 3], unit="s"),
                "n": pd.array([1, None, 3], dtype="Int64"),
                "b": pd.array([True, None, False], dtype="boolean"),
                "s": pd.array(["x", None, "z"], dtype="string"),
            }
        )

    def test_frame_roundtrip(self):
        import pandas as pd

        df = self.frame()
        e = text(df)
        self.assertEqual(e["_DataInfo_"]["PythonClass"], "pandas.DataFrame")
        self.assertEqual(e["_TableData_"]["sex"]["_EnumKey_"], ["F", "M"])
        self.assertTrue(e["_TableData_"]["sex"]["_EnumOrdered_"])
        cols = jd.decode(e)
        self.assertEqual(cols["name"], ["a", "b", None])
        self.assertEqual(cols["sex"], ["M", "F", "M"])
        pd.testing.assert_frame_equal(jd.decode(e, restore=True), df)
        for idx in ("name", ["name", "age"]):
            pd.testing.assert_frame_equal(roundtrip(df.set_index(idx)), df.set_index(idx))
        labeled = df.copy()
        labeled.index = ["r1", "r2", "r3"]
        self.assertEqual(text(labeled)["_TableRows_"], ["r1", "r2", "r3"])
        pd.testing.assert_frame_equal(roundtrip(labeled), labeled)

    def test_files(self):
        import pandas as pd

        df = self.frame()
        tmp = tempfile.mkdtemp()
        try:
            for ext in ("json", "jdb", "bjd"):
                f = os.path.join(tmp, "t." + ext)
                jd.save({"df": df}, f)
                pd.testing.assert_frame_equal(jd.load(f, restore=True)["df"], df)
        finally:
            shutil.rmtree(tmp)

    def test_records(self):
        import pandas as pd

        df = pd.DataFrame({"x": [1, 2], "y": [0.5, np.nan], "c": pd.Categorical(["u", "v"])})
        df.index = ["r1", "r2"]
        e = text(df.set_index(pd.Index(["r1", "r2"])), table="records")
        self.assertEqual(e["_TableCols_"], ["x", "y", "c"])
        self.assertEqual(e["_TableRows_"], ["r1", "r2"])
        self.assertEqual(e["_TableRecords_"], [[1, 0.5, "u"], [2, "_NaN_", "v"]])
        back = jd.decode(e, restore=True)
        self.assertEqual(back.index.tolist(), ["r1", "r2"])
        self.assertEqual(back["x"].tolist(), [1, 2])
        dup = pd.DataFrame([[1, 2]], columns=["a", "a"])
        self.assertEqual(list(text(dup)["_TableData_"]), ["a", "a_"])
        bad = {
            "_DataInfo_": {
                "PythonClass": "pandas.DataFrame",
                "Dtypes": {"x": "nonsense", "q": "Int64"},
            }
        }
        bad["_TableData_"] = {"x": [1, 2]}
        self.assertEqual(jd.decode(bad, restore=True)["x"].tolist(), [1, 2])
        named = text(df.rename_axis("k"), table="records")
        self.assertEqual(named["_TableIndex_"], "k")
        self.assertEqual(named["_TableRows_"], [])

    def test_series_and_categorical(self):
        import pandas as pd

        s = pd.Series([1.0, 2.0], index=pd.Index(["a", "b"], name="k"), name="v")
        e = text(s)
        self.assertEqual(e["_ArrayLabel_"], ["k"])
        self.assertEqual(e["_ArrayCoords_"], [["a", "b"]])
        back = jd.decode(e, restore=True)
        self.assertEqual(back.to_dict(), {"a": 1.0, "b": 2.0})
        self.assertEqual((back.name, back.index.name), ("v", "k"))
        plain = pd.Series([1, 2], name="p")
        self.assertEqual(roundtrip(plain).tolist(), [1, 2])
        self.assertEqual(roundtrip(plain).name, "p")
        self.assertEqual(text(pd.Series(["x", None])), ["x", None])
        cat = pd.Series(pd.Categorical(["a", "b", "a"]))
        self.assertEqual(roundtrip(cat).cat.categories.tolist(), ["a", "b"])
        c = pd.Categorical(["lo", "hi", None], categories=["lo", "hi"])
        e = text(c)
        self.assertEqual(e["_EnumValue_"]["_ArrayData_"], [1, 2, 0])
        back = jd.decode(e, restore=True)
        self.assertEqual(list(back.categories), ["lo", "hi"])
        self.assertEqual(back.codes.tolist(), [0, 1, -1])
        self.assertEqual(jd.decode(e), ["lo", "hi", None])

    def test_interchange(self):
        import pandas as pd

        class Interchange(object):
            def __init__(self, df):
                self.df = df

            def __dataframe__(self, *a, **k):
                return self.df.__dataframe__(*a, **k)

        if not hasattr(pd.DataFrame, "__dataframe__"):
            self.skipTest("pandas has no __dataframe__")
        e = jd.encode(Interchange(pd.DataFrame({"a": [1, 2], "b": ["x", "y"]})))
        self.assertEqual(list(e["_TableData_"].keys()), ["a", "b"])


@unittest.skipUnless(HAVE_XARRAY, "xarray is not installed")
class TestXarray(unittest.TestCase):
    def test_dataarray(self):
        import xarray as xr

        da = xr.DataArray(
            np.arange(6.0).reshape(2, 3),
            dims=("x", "t"),
            coords={"x": [10, 20], "t": [0.0, 0.5, 1.0], "lbl": ("x", ["p", "q"])},
            name="v",
            attrs={"units": "mV"},
        )
        da.coords["t"].attrs["units"] = "s"
        e = text(da)
        self.assertEqual(e["_ArrayLabel_"], ["x", "t"])
        self.assertEqual(e["_ArrayUnits_"], ["", "s"])
        self.assertEqual(e["_DataInfo_"]["Name"], "v")
        back = jd.decode(e, restore=True)
        xr.testing.assert_identical(back, da)
        self.assertEqual(back.coords["t"].attrs, {"units": "s"})
        self.assertEqual(jd.decode(e).shape, (2, 3))

    def test_no_coords_dataset_and_strings(self):
        import xarray as xr

        bare = xr.DataArray(np.zeros((2, 2)), dims=("a", "b"))
        e = text(bare)
        self.assertNotIn("_ArrayCoords_", e)
        xr.testing.assert_identical(jd.decode(e, restore=True), bare)
        part = xr.DataArray(np.zeros(3), dims=("a",), coords={"a": [1, 2, 3]})
        two = xr.DataArray(np.zeros((3, 2)), dims=("a", "b"), coords={"a": [1, 2, 3]})
        self.assertEqual(text(two)["_ArrayCoords_"][1]["_ArrayData_"], [0, 1])
        ds = xr.Dataset({"p": part, "q": part * 2}, attrs={"site": "x"})
        back = roundtrip(ds)
        self.assertIsInstance(back, xr.Dataset)
        self.assertEqual(back.attrs, {"site": "x"})
        self.assertEqual(sorted(back.data_vars), ["p", "q"])
        s = xr.DataArray(np.array(["u", "v"]), dims=("a",))
        self.assertEqual(jd.decode(text(s)), ["u", "v"])
        rep = xr.DataArray(np.array(["u", "v"] * 8), dims=("a",), name="w")
        back = jd.decode(text(rep), restore=True)  # an enumeration: the class kept
        self.assertEqual((back.name, back.values.tolist()), ("w", ["u", "v"] * 8))


@unittest.skipUnless(HAVE_TORCH, "torch is not installed")
class TestTorch(unittest.TestCase):
    def test_tensor(self):
        import torch

        for t in (
            torch.arange(6, dtype=torch.float32).reshape(2, 3),
            torch.ones(3, dtype=torch.bfloat16),
            torch.tensor([1 + 2j, 3j]),
            torch.ones(2, requires_grad=True),
        ):
            back = roundtrip(t)
            self.assertIsInstance(back, torch.Tensor)
            self.assertEqual(back.dtype, t.dtype)
            self.assertTrue(torch.equal(back, t.detach()))
        self.assertIsInstance(roundtrip(torch.ones(2), restore=False), np.ndarray)


@unittest.skipUnless(HAVE_POLARS, "polars is not installed")
class TestPolars(unittest.TestCase):
    def test_frame(self):
        import polars as pl

        df = pl.DataFrame(
            {
                "a": [1, None, 3],
                "b": ["x", "y", None],
                "c": pl.Series(["u", "v", "u"], dtype=pl.Categorical),
            }
        )
        e = text(df)
        self.assertEqual(e["_TableData_"]["a"]["_ArrayType_"], "double")
        self.assertEqual(e["_TableData_"]["c"]["_EnumValue_"]["_ArrayData_"], [1, 2, 1])
        back = jd.decode(e, restore=True)
        self.assertIsInstance(back, pl.DataFrame)
        self.assertEqual(back["b"].to_list(), ["x", "y", None])
        self.assertEqual(text(pl.Series([1, 2]))["_ArraySize_"], [2])
        if hasattr(pl, "Enum"):  # an Enum keeps its fixed category order
            s = pl.Series(["hi", "lo", None], dtype=pl.Enum(["lo", "hi"]))
            e = text(pl.DataFrame({"e": s}))["_TableData_"]["e"]
            self.assertEqual(e["_EnumKey_"], ["lo", "hi"])
            self.assertEqual(e["_EnumValue_"]["_ArrayData_"], [2, 1, 0])


@unittest.skipUnless(HAVE_ARROW, "pyarrow is not installed")
class TestArrow(unittest.TestCase):
    def test_table(self):
        import pyarrow as pa

        t = pa.table(
            {"a": pa.array([1, None, 3]), "c": pa.array(["u", "v", "u"]).dictionary_encode()}
        )
        e = text(t)
        self.assertEqual(e["_TableData_"]["a"]["_ArrayData_"][1], "_NaN_")
        self.assertEqual(e["_TableData_"]["c"]["_EnumKey_"], ["u", "v"])
        back = jd.decode(e, restore=True)
        self.assertIsInstance(back, pa.Table)
        self.assertTrue(str(back.schema.field("c").type).startswith("dictionary"))
        self.assertEqual(text(pa.chunked_array([[1, 2], [3]]))["_ArraySize_"], [3])
        self.assertEqual(text(pa.array(["p"])), ["p"])
        self.assertEqual(list(text(t.to_batches()[0])["_TableData_"]), ["a", "c"])

        class Stream(object):  # only the Arrow C stream protocol (duckdb, polars, ...)
            def __arrow_c_stream__(self, requested_schema=None):
                return t.__arrow_c_stream__(requested_schema)

        if hasattr(t, "__arrow_c_stream__"):
            self.assertEqual(list(jd.encode(Stream())["_TableData_"]), ["a", "c"])


@unittest.skipUnless(HAVE_PIL, "Pillow is not installed")
class TestPIL(unittest.TestCase):
    def test_image(self):
        from PIL import Image

        img = Image.new("RGB", (3, 2), (1, 2, 3))
        e = text(img)
        self.assertEqual(e["_ArraySize_"], [2, 3, 3])
        self.assertEqual(e["_DataInfo_"]["Mode"], "RGB")
        back = jd.decode(e, restore=True)
        self.assertEqual((back.mode, back.size), ("RGB", (3, 2)))
        self.assertEqual(back.getpixel((0, 0)), (1, 2, 3))
        grey = jd.decode(text(img.convert("1")), restore=True)
        self.assertEqual(grey.mode, "1")


if __name__ == "__main__":
    unittest.main()

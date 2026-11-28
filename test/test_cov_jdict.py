"""Coverage tests for jdata.jdictionary, jschema, jpath, njencode, njdigest, njdoi and zlibmt

Run:
    python -m unittest -v test.test_cov_jdict
"""

import gzip
import io
import json
import os
import sys
import tempfile
import unittest
import zlib
from unittest import mock

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import jdata.jdictionary as jdm
import jdata.jschema as jsm
import jdata.jpath as jpm
import jdata.njencode as nje
import jdata.njdigest as njd
import jdata.njdoi as njdoi
import jdata.zlibmt as zmt
from jdata.jdictionary import jdict
from jdata.jschema import jsonschema, coerce
from jdata.jpath import jsonpath

try:
    import h5py  # noqa: F401

    HAVE_H5PY = True
except ImportError:
    HAVE_H5PY = False

try:
    import scipy.io  # noqa: F401

    HAVE_SCIPY = True
except ImportError:
    HAVE_SCIPY = False

try:
    import bjdata  # noqa: F401

    HAVE_BJDATA = True
except ImportError:
    HAVE_BJDATA = False


class TmpCase(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory(prefix="pyjdata_cov_jdict_")
        self.tmp = self._td.name

    def tearDown(self):
        self._td.cleanup()

    def path(self, *names):
        return os.path.join(self.tmp, *names)

    def write(self, name, text, mode="w"):
        fn = self.path(name)
        with open(fn, mode) as f:
            f.write(text)
        return fn


class _Resp(object):
    def __init__(self, data):
        self.data = data

    def read(self):
        return self.data

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


# ============================================================================
# jdict
# ============================================================================


class TestJdict(TmpCase):
    def test_construct(self):
        with mock.patch("jdata.load", side_effect=RuntimeError("x")), mock.patch.object(
            jdm, "urlopen", return_value=_Resp(b'{"a": 1}')
        ):
            self.assertEqual(jdict("https://example.com/x.json")(), {"a": 1})
        with mock.patch("jdata.load", side_effect=RuntimeError("x")), mock.patch.object(
            jdm, "urlopen", side_effect=OSError("offline")
        ):
            self.assertEqual(jdict("https://example.com/x.json")(), "https://example.com/x.json")
        with mock.patch("jdata.load", return_value={"b": 2}):
            self.assertEqual(jdict("http://example.com/y.json")(), {"b": 2})
        a = jdict({"k": [1, 2]}, attr={"$": {"units": "mm"}}, schema={"type": "object"})
        b = jdict(a)
        self.assertEqual(b(), {"k": [1, 2]})
        self.assertEqual(b.getattr("$", "units"), "mm")
        self.assertEqual(b.getschema(), {"type": "object"})
        self.assertEqual(b.getschema("json"), '{"type": "object"}')
        with self.assertRaises(ValueError):
            jdict(kind="nosuchkind")
        j = jdict(kind="nosuchkind", schema={"type": "object"})
        self.assertEqual(j.getattr("$", "kind"), "nosuchkind")
        u = jdict(kind="uint8")
        self.assertEqual(u().dtype, np.uint8)

    def test_kinds(self):
        d = jdict(kind="date")
        d.year = 2024
        d.month = 2
        d.day = 3
        self.assertEqual(d(), "2024-02-03")
        with self.assertRaises(ValueError):
            d.month = 13
        t = jdict({"hour": 1, "min": 2, "sec": 3.5}, kind="time")
        self.assertEqual(t(), "01:02:03.500")
        t = jdict({"hour": 1, "min": 2, "sec": 3}, kind="time")
        self.assertEqual(t(), "01:02:03")
        dt = {"year": 2020, "month": 1, "day": 2, "hour": 3, "min": 4, "sec": 5}
        self.assertEqual(jdict(dt, kind="datetime")(), "2020-01-02T03:04:05")
        dt["sec"] = 5.25
        self.assertEqual(jdict(dt, kind="datetime")(), "2020-01-02T03:04:05.250")
        self.assertEqual(jdict({"user": "a", "domain": "b.c"}, kind="email")(), "a@b.c")
        uri = {
            "scheme": "https",
            "host": "h",
            "port": 8080,
            "path": "/p",
            "query": "q=1",
            "fragment": "f",
        }
        self.assertEqual(jdict(uri, kind="uri")(), "https://h:8080/p?q=1#f")
        u = {"time_low": 1, "time_mid": 2, "time_high": 3, "clock_seq": 4, "node": 5}
        self.assertEqual(jdict(u, kind="uuid")(), "00000001-0002-0003-0004-000000000005")
        self.assertEqual(jdict({"year": 1}, kind="date")(), {"year": 1})  # incomplete: raw data
        self.assertIsNone(jdm._formatkind("date", [1]))
        self.assertIsNone(jdm._formatkind("other", {}))
        self.assertIsNone(jdm._getkindschema("zzz"))

    def test_access(self):
        j = jdict({"a": {"b.c": 1, "d": [10, 20, 30]}, "e": [1, 2]})
        self.assertEqual(j.a.d.v(1), 20)
        self.assertEqual(j.a.d.v(slice(0, 2)), [10, 20])
        self.assertEqual(j.a.d.v([0, 2]), [10, 30])
        self.assertEqual(j.a.v("d"), [10, 20, 30])
        self.assertEqual(j.a.d(), [10, 20, 30])
        self.assertEqual(j.a.d(2), 30)
        self.assertEqual(jdict(np.arange(3)).v(1), 1)
        self.assertEqual(jdict(5).v(0), 5)
        self.assertEqual(j.e._currentpath, "$.e")
        self.assertEqual(getattr(j.e, "1")(), 2)
        self.assertIsNone(getattr(j.e, "9")())
        self.assertIsNone(j.e.foo())
        self.assertIsNone(jdict().x())
        self.assertEqual(jdict(np.arange(3)).ndim(), 1)
        self.assertIsNone(jdict(5).zz())
        self.assertEqual(j["a"]["b.c"]._currentpath, "$.a.b\\.c")
        self.assertEqual(j["e"][0](), 1)
        self.assertEqual(j["e"][0]._currentpath, "$.e[0]")
        self.assertEqual(j["$.a.d"](), [10, 20, 30])
        self.assertEqual(jdict(np.arange(3))[1](), 1)
        self.assertIsNone(jdict(5)[0]())
        self.assertEqual(repr(jdict([1])), "jdict([1])")
        self.assertEqual(str(jdict([1])), "[1]")
        self.assertEqual(j._data, j())

    def test_set(self):
        j = jdict()
        j.a = 1
        self.assertEqual(j(), {"a": 1})
        lst = jdict([1])
        setattr(lst, "3", 9)
        self.assertEqual(lst(), [1, None, None, 9])
        setattr(lst, "x", 9)  # non-numeric name on a list: ignored
        self.assertEqual(lst(), [1, None, None, 9])

        class Obj(object):
            pass

        o = jdict(Obj())
        o.name = "z"
        self.assertEqual(o().name, "z")
        k = jdict()
        k["x"] = 2
        self.assertEqual(k(), {"x": 2})
        l2 = jdict([0])
        l2[2] = 5
        self.assertEqual(l2(), [0, None, 5])
        arr = jdict(np.zeros(3))
        arr[1] = 4
        self.assertEqual(arr()[1], 4)
        d = jdict({"a": {"b": 1}})
        d["$.a.b"] = 7
        d["$.a.c[1]"] = 8  # regression: the missing container was a dict, not a list
        self.assertEqual(d(), {"a": {"b": 7, "c": [None, 8]}})
        d["$"] = 0  # the root path is not replaced
        d["{units}"] = "mm"
        self.assertEqual(d["{units}"], "mm")
        self.assertEqual(d.getattr("units"), "mm")
        self.assertEqual(d.getattr(), ["units"])
        self.assertEqual(jdict().getattr(), [])
        self.assertIsNone(d.a.getattr())
        self.assertEqual(d.getattr("$"), {"units": "mm"})
        self.assertIsNone(d.getattr("$.none"))
        d.a.setattr("dims", ["x"])
        self.assertEqual(d.a.getattr(), ["dims"])

    def test_assign_le(self):
        root = jdict({"a": {"b": 1}, "l": [1]})
        root.a.b <= 5
        root.l <= [2]
        self.assertEqual(root(), {"a": {"b": 5}, "l": [2]})
        root["$"] <= {"z": 1}
        self.assertEqual(root(), {"z": 1})
        root["$.new.deep"] <= 3
        self.assertEqual(root()["new"], {"deep": 3})
        sch = {
            "type": "object",
            "properties": {"val": {"binType": "uint8"}, "n": {"type": "integer"}},
        }
        s = jdict({"val": None, "n": 1}, schema=sch)
        s.val <= [1, 2]
        self.assertEqual(s().get("val").dtype, np.uint8)
        s.val <= np.array([3], dtype=np.uint8)
        with self.assertRaises(ValueError):
            s.n <= "str"
        # the cast failure is swallowed, then validation reports the type
        with self.assertRaises(ValueError):
            s.val <= ["a"]
        s.other <= 1  # no subschema: assigned as is
        self.assertEqual(s()["other"], 1)

    def test_json_and_info(self):
        j = jdict({"a": [1, 2]})
        self.assertEqual(json.loads(j.tojson()), {"a": [1, 2]})
        fn = self.write("x.json", '{"q": 1}')
        self.assertEqual(jdict().fromjson(fn)(), {"q": 1})
        with mock.patch("jdata.load", side_effect=RuntimeError("x")):
            self.assertEqual(jdict().fromjson('{"r": 2}')(), {"r": 2})
            self.assertEqual(jdict().fromjson(fn)(), {"q": 1})
            self.assertEqual(jdict().fromjson(5)(), None)
        self.assertEqual(j.keys(), ["a"])
        self.assertEqual(j.a.keys(), [0, 1])
        self.assertEqual(jdict(5).keys(), [])
        self.assertEqual(j.len(), 1)
        self.assertEqual(j.a.len(), 2)
        self.assertEqual(jdict(5).len(), 0)
        self.assertEqual(jdict(np.zeros((2, 3))).size(), (2, 3))
        self.assertEqual(jdict([[1, 2]]).size(), (1, 2))
        self.assertEqual(j.a.size(), (2,))
        self.assertEqual(jdict(5).size(), ())
        self.assertTrue(j.iskey("a"))
        self.assertTrue(j.a.iskey(1))
        self.assertFalse(j.a.iskey("x"))
        self.assertFalse(jdict(5).iskey(0))
        self.assertTrue(j.isfield("a"))
        j.a.rmfield(0)
        self.assertEqual(j(), {"a": [2]})
        j.rmfield("a")
        self.assertEqual(j(), {})

    def test_schema(self):
        fn = self.write("s.json", '{"type": "integer"}')
        j = jdict(5)
        self.assertIs(j.setschema(None), j)
        with self.assertRaises(ValueError):
            j.validate()
        self.assertEqual(j.validate(fn), [])
        with mock.patch("jdata.load", side_effect=RuntimeError("x")):
            j.setschema('{"type": "string"}')
            self.assertEqual(len(j.validate()), 1)
            j.setschema(fn)
            self.assertEqual(j.getschema(), {"type": "integer"})
        k = jdict({"a": 1}, schema={"type": "object", "properties": {"b": {"type": "string"}}})
        self.assertEqual(k.a.validate(), [])  # no subschema for $.a

    def test_attr2schema(self):
        j = jdict({"a": {"b.c": 1}})
        j.setattr("$", ":type", "object")
        j.setattr("$.a", ":minProperties", 1)
        j.setattr("$.a", "other", 1)
        j.setattr("$.a.b\\.c", ":type", "integer")
        j.setattr("$.a.b\\.c.deep", ":type", "integer")
        j.setattr("$x", ":type", "integer")
        s = j.attr2schema(title="T", description="D")
        self.assertEqual(s["title"], "T")
        self.assertEqual(s["properties"]["a"]["properties"]["b.c"]["type"], "integer")
        self.assertEqual(jdict().attr2schema(), {"type": "object"})
        self.assertEqual(j.a.attr2schema()["minProperties"], 1)

    def test_dims(self):
        data = np.arange(24).reshape(2, 3, 4)
        j = jdict(data)
        j.setattr("$", "dims", ["x", "y", "z"])
        j.setattr("$", "coords", {"x": ["a", "b"], "z": [10, 20, 30, 40]})
        self.assertEqual(j.x("b")().shape, (3, 4))
        self.assertEqual(j.x("b")._attr["$"]["dims"], ["y", "z"])
        self.assertEqual(j.z(20)().shape, (2, 3))
        self.assertEqual(j.z([10, 30])().shape, (2, 3, 2))
        self.assertEqual(j.x(["a", "b"])().shape, (2, 3, 4))
        self.assertEqual(j.x({"start": "a", "stop": "b"})().shape, (2, 3, 4))
        self.assertEqual(j.x({"start": None})().shape, (2, 3, 4))
        self.assertEqual(j.x(0)().shape, (3, 4))
        self.assertEqual(j.y(1)().shape, (2, 4))
        with self.assertRaises(ValueError):
            j.z(99)
        k = jdict(data)
        k.setattr("$", "dims", ["x", "y", "z"])
        self.assertEqual(k.y(2)().shape, (2, 4))
        nl = jdict([1])
        nl.setattr("$", "dims", ["x"])
        self.assertIsNone(nl.x(0))
        self.assertEqual(jdm._coordlookup(None, 3, "x"), 3)
        self.assertEqual(jdm._coordlookup([1, 2], [1.0, 2.0], "x"), [0, 1])
        self.assertEqual(jdm._coordlookup([1, 2], 2, "x"), 1)

    def test_helpers(self):
        self.assertEqual(jdm._esckey("a.b\\.c"), "a\\.b\\.c")
        self.assertEqual(jdm._split_path("a[1].b\\.c[x"), ["a", 1, "b.c"] + ["x"])
        self.assertEqual(jdm._split_path("[2]"), [2])
        d = {"a": [None]}
        jdm._set_nested(d, ["a", 0, "b"], 1)
        jdm._set_nested(d, ["c", "d"], 2)
        jdm._set_nested(d, ["a", 2, "x"], 3)
        self.assertEqual(d, {"a": [{"b": 1}, None, {"x": 3}], "c": {"d": 2}})
        e = {}
        jdm._set_nested(e, ["l", 1, 0], 5)
        self.assertEqual(e, {"l": [None, [5]]})
        data = {"a": {"b": [{"k": 1}, {"k": 2, "z": {"k": 3}}]}, "o": None}
        self.assertIs(jdm._simple_jsonpath(data, "$"), data)
        self.assertIs(jdm._simple_jsonpath(data, "$."), data)
        self.assertEqual(jdm._simple_jsonpath(data, "$.a.b[1].k"), 2)
        self.assertIsNone(jdm._simple_jsonpath(data, "$.a.b[5]"))
        self.assertIsNone(jdm._simple_jsonpath(data, "$.o.x"))
        self.assertEqual(jdm._simple_jsonpath(data, "$...k"), [1, 2, 3])
        self.assertEqual(jdm._simple_jsonpath(data, "$.a..k"), [1, 2, 3])
        self.assertEqual(jdm._simple_jsonpath(data, "$...z.k"), [3])
        self.assertEqual(jdm._simple_jsonpath(data, "$...b[0]"), [data["a"]["b"]])
        self.assertIs(jdm._simple_jsonpath(data, "$.a.."), data["a"])

        class O(object):
            x = 4

        self.assertEqual(jdm._simple_jsonpath({"o": O()}, "$.o.x"), 4)
        jdm._simple_jsonpath_set(data, "$", 1)
        jdm._simple_jsonpath_set(data, "$.n", 1)
        self.assertEqual(data["n"], 1)


# ============================================================================
# jschema
# ============================================================================


class TestJschema(TmpCase):
    def test_load_schema(self):
        fn = self.write("s.json", '{"type": "number"}')
        self.assertEqual(jsonschema(1.5, fn), (True, []))
        self.assertEqual(jsonschema(1, '{"type": "integer"}'), (True, []))
        with mock.patch("urllib.request.urlopen", return_value=_Resp(b'{"type": "string"}')):
            self.assertEqual(jsonschema("x", "https://example.com/s.json"), (True, []))
        self.assertEqual(jsonschema('{"type": "string", "default": "d"}'), "d")
        self.assertEqual(jsonschema({"a": {"b": 1}}, resolveref="#/a/b"), 1)

    def test_validate_core(self):
        self.assertEqual(jsonschema(1, True), (True, []))
        self.assertFalse(jsonschema(1, {"not": True})[0])
        self.assertFalse(jsonschema(1, {"allOf": [False]})[0])
        self.assertEqual(jsonschema(1, {}), (True, []))
        root = {"definitions": {"i": {"type": "integer"}}, "$ref": "#/definitions/i"}
        self.assertTrue(jsonschema(1, root)[0])
        self.assertFalse(jsonschema(1, {"$ref": "#/nope"})[0])
        self.assertTrue(jsonschema(1, {"$ref": "http://elsewhere"})[0])
        self.assertFalse(jsonschema("x", {"type": ["integer", "null"]})[0])
        self.assertTrue(jsonschema(None, {"type": ["integer", "null"]})[0])
        self.assertFalse(jsonschema(3, {"enum": [1, 2]})[0])
        self.assertTrue(jsonschema(None, {"enum": [""]})[0])
        self.assertFalse(jsonschema(3, {"const": 4})[0])
        for val, typ, ok in [
            (True, "boolean", True),
            (1.0, "integer", True),
            (1.5, "integer", False),
            ("1", "integer", False),
            (True, "integer", False),
            (True, "number", False),
            ([1], "array", True),
            (np.zeros(2), "array", True),
            ("a", "array", False),
            ({}, "object", True),
            (1, "custom", True),
        ]:
            self.assertEqual(jsonschema(val, {"type": typ})[0], ok, (val, typ))
        for v, name in [
            (None, "null"),
            (True, "boolean"),
            (1, "integer"),
            (1.5, "number"),
            ("s", "string"),
            ([1], "array"),
            ({}, "object"),
            (np.zeros(1), "array"),
            (object(), "unknown"),
        ]:
            self.assertEqual(jsm._gettype(v), name)
        self.assertTrue(jsm._values_equal("", None))

    def test_numeric_string(self):
        s = {
            "minimum": 2,
            "maximum": 5,
            "exclusiveMinimum": 2,
            "exclusiveMaximum": 5,
            "multipleOf": 2,
        }
        self.assertEqual(len(jsonschema(1, s)[1]), 3)
        self.assertEqual(len(jsonschema(6, s)[1]), 2)
        self.assertTrue(jsonschema(4, s)[0])
        self.assertTrue(jsonschema(0.3, {"multipleOf": 0.1})[0])
        s = {"minLength": 3, "maxLength": 4, "pattern": "^a", "format": "email"}
        self.assertEqual(len(jsonschema("b", s)[1]), 3)
        self.assertEqual(len(jsonschema("bbbbb", s)[1]), 3)
        self.assertTrue(jsonschema("a@b.c", {"format": "email"})[0])
        self.assertTrue(jsonschema("x", {"format": "unknown"})[0])

    def test_binary(self):
        self.assertFalse(jsonschema(np.zeros(2), {"binType": "bad"})[0])
        self.assertFalse(jsonschema([1], {"binType": "uint8"})[0])
        self.assertFalse(jsonschema(np.zeros(2), {"binType": "uint8"})[0])
        self.assertTrue(jsonschema(np.zeros(2, np.uint8), {"binType": "uint8", "minDims": 2})[0])
        self.assertFalse(jsonschema(np.zeros(2), {"minDims": 3})[0])
        self.assertFalse(jsonschema(np.zeros(5), {"maxDims": [3]})[0])
        self.assertFalse(jsonschema(np.zeros((2, 2)), {"minDims": 1})[0])
        self.assertTrue(jsonschema(np.zeros((1, 3)), {"minDims": 3})[0])
        self.assertFalse(jsonschema(np.zeros((2, 2)), {"minDims": [3, 1, 1]})[0])
        self.assertFalse(jsonschema(np.zeros((2, 4)), {"maxDims": [3, 3]})[0])
        self.assertTrue(jsonschema(np.zeros(3), {"type": "array", "items": {"type": "number"}})[0])

    def test_arrays_objects(self):
        s = {"minItems": 2, "maxItems": 3, "uniqueItems": True}
        self.assertEqual(len(jsonschema([1], s)[1]), 1)
        self.assertEqual(len(jsonschema([1, 1, 2, 3], s)[1]), 2)
        self.assertTrue(jsonschema([[1], [2]], {"uniqueItems": True})[0])

        class Weird(object):
            def __eq__(self, other):
                raise RuntimeError("no compare")

        self.assertTrue(jsonschema([Weird(), Weird()], {"uniqueItems": True})[0])
        self.assertFalse(
            jsonschema([1, "a"], {"items": [{"type": "integer"}, {"type": "integer"}]})[0]
        )
        self.assertFalse(jsonschema([1, "a"], {"items": {"type": "integer"}})[0])
        self.assertTrue(jsonschema([1, "a"], {"contains": {"type": "string"}})[0])
        self.assertFalse(jsonschema([1], {"contains": {"type": "string"}})[0])
        self.assertTrue(jsonschema(np.zeros(0), {"minItems": 0})[0])
        s = {
            "minProperties": 2,
            "maxProperties": 2,
            "required": ["a"],
            "properties": {"a": {"type": "integer"}},
            "patternProperties": {"^x": {"type": "string"}},
            "additionalProperties": False,
        }
        self.assertTrue(jsonschema({"a": 1, "x1": "s"}, s)[0])
        errs = jsonschema({"a": "no", "x1": 1, "z": 1}, s)[1]
        self.assertEqual(len(errs), 4)
        self.assertEqual(len(jsonschema({}, s)[1]), 2)
        self.assertFalse(jsonschema({"z": 1}, {"additionalProperties": {"type": "string"}})[0])

    def test_composition_ifthen(self):
        self.assertFalse(jsonschema(1, {"anyOf": [{"type": "string"}]})[0])
        self.assertTrue(jsonschema(1, {"anyOf": [{"type": "string"}, {"type": "integer"}]})[0])
        self.assertFalse(jsonschema(1, {"oneOf": [{"type": "integer"}, {"type": "number"}]})[0])
        self.assertFalse(jsonschema(1, {"not": {"type": "integer"}})[0])
        s = {"if": {"type": "integer"}, "then": {"minimum": 5}, "else": {"type": "string"}}
        self.assertFalse(jsonschema(1, s)[0])
        self.assertFalse(jsonschema(1.5, s)[0])
        self.assertTrue(jsonschema(6, s)[0])
        self.assertTrue(jsonschema(1, {"if": {"type": "integer"}})[0])

    def test_generate(self):
        root = {"definitions": {"n": {"type": "number", "minimum": 1.5}}}
        g = lambda s, mode="all": jsonschema(s, generate=mode)
        self.assertIsNone(g({}))
        self.assertEqual(
            jsm._generatedata({"$ref": "#/definitions/n"}, {"rootschema": root, "generate": "all"}),
            1.5,
        )
        self.assertIsNone(g({"$ref": "#/missing"}))
        self.assertEqual(g({"const": 3}), 3)
        self.assertEqual(g({"enum": ["a", "b"]}), "a")
        self.assertIsNone(g({"type": []}))
        self.assertEqual(g({"type": ["integer", "null"], "minimum": 3}), 3)
        self.assertEqual(g({"properties": {"a": {"type": "boolean"}}}), {"a": False})
        self.assertEqual(g({"items": {"type": "null"}, "minItems": 2}), [None, None])
        self.assertEqual(g({"binType": "uint8", "minDims": [2, 2]}).shape, (2, 2))
        self.assertEqual(g({"binType": "int16"}).shape, (1,))
        self.assertIsNone(g({"type": "null"}))
        self.assertEqual(g({"type": "integer", "exclusiveMinimum": 2, "multipleOf": 3}), 3)
        self.assertEqual(g({"type": "number", "exclusiveMinimum": 2, "multipleOf": 0.5}), 2.5)
        self.assertEqual(g({"type": "number", "minimum": 1}), 1.0)
        self.assertEqual(g({"type": "string", "format": "email"}), "user@example.com")
        self.assertEqual(g({"type": "string", "minLength": 3}), "aaa")
        self.assertEqual(
            g({"type": "array", "items": [{"type": "integer"}, {"type": "string"}]}), [0, ""]
        )
        self.assertEqual(g({"type": "array", "minItems": 1}), [None])
        s = {
            "type": "object",
            "required": ["a"],
            "properties": {
                "a": {"type": "integer"},
                "b": {"type": "string", "default": "x"},
                "c": True,
            },
        }
        self.assertEqual(g(s, "all"), {"a": 0, "b": "x", "c": None})
        self.assertEqual(g(s, "required"), {"a": 0})
        self.assertEqual(g(s, "requireddefaults"), {"a": 0, "b": "x"})
        self.assertEqual(g(s, "none"), {})
        self.assertEqual(g({"type": "object", "required": ["q"]}), {"q": None})
        self.assertEqual(
            g(
                {
                    "allOf": [
                        {"properties": {"a": {"const": 1}}},
                        {"properties": {"b": {"const": 2}}},
                    ]
                }
            ),
            {"a": 1, "b": 2},
        )
        self.assertIsNone(g({"title": "nothing"}))

    def test_subschema(self):
        s = {
            "definitions": {"item": {"type": "object", "properties": {"v": {"type": "integer"}}}},
            "type": "object",
            "properties": {
                "a.b": {"type": "string"},
                "list": {"type": "array", "items": {"$ref": "#/definitions/item"}},
                "tup": {"type": "array", "items": [{"type": "integer"}]},
                "bad": {"$ref": "#/nope"},
            },
        }
        gs = lambda p: jsonschema(s, getsubschema=p)
        self.assertIs(gs("$"), s)
        self.assertIs(gs("$."), s)
        self.assertEqual(gs("$.a\\.b"), {"type": "string"})
        self.assertEqual(gs("$.list[0].v"), {"type": "integer"})
        self.assertEqual(gs("$.tup[0]"), {"type": "integer"})
        self.assertIsNone(gs("$.bad.x"))
        self.assertIsNone(gs("$.a\\.b[0]"))
        self.assertIsNone(gs("$.zz"))
        self.assertIsNone(gs("$.a\\.b.zz"))
        self.assertEqual(gs("$.list[0[x"), None)
        s2 = {"properties": {"x.y": {"properties": {"z": {"type": "null"}}}}}
        self.assertEqual(jsonschema(s2, getsubschema="$.x\\.y.z"), {"type": "null"})
        self.assertEqual(jsm._getsubschema(s2, "\\.x\\.y"), None)

    def test_resolveref(self):
        root = {"a": [{"b": 1}], "c~d": {"e/f": 2}}
        self.assertIs(jsm._resolveref("#", root), root)
        self.assertEqual(jsm._resolveref("#/a/0/b", root), 1)
        self.assertEqual(jsm._resolveref("/c~0d/e~1f", root), 2)
        self.assertIsNone(jsm._resolveref("#/a/5", root))
        self.assertIsNone(jsm._resolveref("#/a/x", root))
        self.assertIsNone(jsm._resolveref("#/a/0/b/c", root))

    def test_coerce(self):
        self.assertEqual(coerce([1, 2], {"binType": "uint8"}).dtype, np.uint8)
        self.assertEqual(coerce([1], {}), [1])
        self.assertEqual(coerce([1], {"binType": "nope"}), [1])
        self.assertEqual(coerce(["a"], {"binType": "uint8"}), ["a"])
        self.assertEqual(coerce([1], 5), [1])


# ============================================================================
# jpath
# ============================================================================


class TestJpath(unittest.TestCase):
    def test_paths(self):
        data = {"a": [{"b": 1}, {"b": 2}], "c": {"d": {"b": 3}}, "e": [[1, 2], [3]]}
        self.assertEqual(jsonpath(data, "$..b"), [1, 2, 3])
        self.assertEqual(jsonpath(data, "$.a[1].b"), 2)
        self.assertEqual(jsonpath([{"q": [1, 2]}, {"q": [3]}], "$..q"), [1, 2, 3])
        self.assertEqual(jsonpath({"x": {"y": 5}}, "$..y"), 5)
        with self.assertRaises(ValueError):
            jsonpath(5, "$.a")


# ============================================================================
# njencode
# ============================================================================


class TestNjencode(TmpCase):
    def test_names_and_errors(self):
        self.assertEqual(nje.attachment_name("abc", "zlib", ".bnii"), "abc_zlib.bnii")
        self.assertEqual(nje.attachment_name("abc", "", ".bnii"), "abc.bnii")
        with self.assertRaises(ValueError):
            nje.encode_attachment(self.path("x.foo"), ".foo")
        with self.assertRaises(ValueError):
            nje._load_plain(self.path("x.foo"), ".foo")

    def test_loaders(self):
        with mock.patch("jdata.jfile.loadsnirf", return_value={"nirs": 1}):
            self.assertEqual(nje._load_plain("x.snirf", ".snirf"), {"SNIRFData": {"nirs": 1}})
        with mock.patch("jdata.jgifti.gii2jgii", return_value={"GIFTIData": 1}):
            self.assertEqual(nje._load_plain("x.gii", ".gii"), {"GIFTIData": 1})
        with mock.patch("jdata.jmef3.mef32jmef3", return_value={"MEF3Data": 1}):
            self.assertEqual(nje._load_plain("x.mefd", ".mefd"), {"MEF3Data": 1})
        fn = self.write("m.jmsh", '{"MeshNode": [[1, 2, 3]]}')
        header, payload, ext, keys = nje.encode_attachment(fn, ".jmsh")
        self.assertEqual(header, {})
        self.assertEqual(ext, ".bmsh")
        self.assertEqual(keys, ("MeshNode",))

    @unittest.skipUnless(HAVE_SCIPY, "scipy not installed")
    def test_mat(self):
        from scipy.io import savemat

        fn = self.path("m.mat")
        savemat(fn, {"a": np.arange(3)})
        self.assertEqual(nje._load_mat(fn)["a"].tolist(), [0, 1, 2])
        header, payload, ext, keys = nje.encode_attachment(fn, ".mat")
        self.assertEqual(keys, ("a",))

    @unittest.skipUnless(HAVE_H5PY, "h5py not installed")
    def test_mat73(self):
        fn = self.path("v73.mat")
        with h5py.File(fn, "w") as h:
            h.create_dataset("a", data=np.arange(3.0))
        self.assertEqual(nje._load_mat(fn)[0]["a"].tolist(), [0.0, 1.0, 2.0])
        # a non-dict result is wrapped
        header, payload, ext, keys = nje.encode_attachment(fn, ".mat")
        self.assertEqual(keys, ("Data",))

    def test_gzipped_unlink_error(self):
        fn = self.path("x.gii.gz")
        with gzip.open(fn, "wb") as f:
            f.write(b"<xml/>")
        with mock.patch.object(
            nje, "_load_plain", return_value={"GIFTIData": 1}
        ), mock.patch.object(nje.os, "unlink", side_effect=OSError("busy")):
            data = nje._load(fn, ".gii.gz")
        self.assertTrue(data["GIFTISource"]["Gzipped"])


# ============================================================================
# njdigest
# ============================================================================


class TestNjdigest(TmpCase):
    def test_decode(self):
        self.assertEqual(njd._decode(np.array([b"ab", b"cd"])), ["ab", "cd"])
        self.assertEqual(njd._decode(np.array([b"ab"])), "ab")
        self.assertEqual(njd._decode(np.array([b"x", 1], dtype=object)), ["x", 1])

    @unittest.skipUnless(HAVE_H5PY, "h5py not installed")
    def test_hdf5(self):
        fn = self.path("d.h5")
        with h5py.File(fn, "w") as h:
            g = h.create_group("a/b/c")
            g.create_dataset("v", data=np.arange(3))
            h.create_dataset("big", data=np.arange(1000))
        d = njd.hdf5_digest(fn, maxdepth=1)
        self.assertIn("a", d)
        with mock.patch("h5py.Dataset.__getitem__", side_effect=RuntimeError("bad")):
            d = njd.hdf5_digest(fn)
        self.assertIn(
            "_ArrayType_",
            d["big"] if "big" in d else d["HDF5Data"]["big"] if "HDF5Data" in d else d,
        )
        self.assertIn("EEGLABData", njd.eeglab_digest(fn))

    @unittest.skipUnless(HAVE_SCIPY, "scipy not installed")
    def test_mat(self):
        from scipy.io import savemat

        fn = self.path("e.set")
        savemat(fn, {"EEG": np.ones(3)})
        self.assertEqual(njd.eeglab_digest(fn)["EEGLABData"]["EEG"]["_ArraySize_"], [1, 3])
        with mock.patch.dict(sys.modules, {"scipy.io": None}):
            self.assertIn("_Unreadable_", njd.mat_digest(fn))

    def test_vest(self):
        fn = self.write("v.mat", "/NumWaves 2\n/Name  \n/Vals 1.5 x 3\n/Matrix\n1 2\n\n3 4\n")
        h = njd.vest_header(fn)["VESTHeader"]
        self.assertEqual(h["NumWaves"], 2)
        self.assertIsNone(h["Name"])
        self.assertEqual(h["Vals"], [1.5, "x", 3])
        self.assertEqual(h["NumRows"], 2)

    def test_edf_nums(self):
        hdr = bytearray(b" " * 256)
        hdr[0:8] = b"0       "
        hdr[184:192] = b"512     "
        hdr[236:244] = b"1       "
        hdr[244:252] = b"1       "
        hdr[252:256] = b"1   "
        sig = bytearray(b" " * 256)
        sig[0:16] = b"EEG Fz          "
        sig[120:128] = b"abc     "  # unparsable physical minimum
        fn = self.write("x.edf", bytes(hdr + sig), "wb")
        h = njd.edfheader(fn)
        self.assertIsNotNone(h)

    def test_bv(self):
        vhdr = (
            "Brain Vision Data Exchange Header File Version 1.0\n"
            "[Common Infos]\nDataFile=x.eeg\nNumberOfChannels=2\nSamplingInterval=2.5\n"
            "[Channel Infos]\nCh1=Fp1,,0.1,uV\nCh2=Fp2,ref,bad,uV\nXx=ignored\n"
            "[Comment]\nfree text\n"
        )
        fn = self.write("x.vhdr", vhdr)
        h = njd.bvheader(fn)["VHDRHeader"]
        self.assertEqual(h["CommonInfos"]["NumberOfChannels"], 2)
        self.assertEqual(h["CommonInfos"]["SamplingInterval"], 2.5)
        self.assertEqual(h["ChannelInfos"]["resolution"], [0.1, None])
        self.assertEqual(h["Comment"], "free text")
        vmrk = "[Marker Infos]\nMk1=Stimulus,S1,x,1,0\nOther=1\n[Common Infos]\nnote line\nCodepage=UTF-8\n"
        fn = self.write("x.vmrk", vmrk)
        h = njd.bvheader(fn)["VMRKHeader"]
        self.assertEqual(h["MarkerInfos"]["position"], [None])
        self.assertEqual(h["CommonInfos"]["_Text_"], ["note line"])


# ============================================================================
# njdoi
# ============================================================================


class TestNjdoi(unittest.TestCase):
    def test_datacite_extras(self):
        doc = {
            "dataset_description.json": {
                "Name": "T",
                "ReferencesAndLinks": ["", "10.1234/abc", "https://x"],
                "Funding": ["", "NIH: R01", "Gift"],
                "Acknowledgements": ["someone"],
            },
            "sub-01": {"a": {"b": {"c": {"d": {"e": {"sub-01_task-rest_bold.nii": 1}}}}}},
        }
        rec = njdoi.datacite(doc, "db", "ds", manifest=[])
        self.assertEqual(rec["fundingReferences"][0], {"funderName": "NIH", "awardNumber": "R01"})
        self.assertEqual(rec["contributors"], [{"name": "someone", "contributorType": "Other"}])


# ============================================================================
# zlibmt
# ============================================================================


class TestZlibmt(unittest.TestCase):
    def test_bad_index(self):
        with self.assertRaises(ValueError):
            zmt.decompress_parallel(b"x", None)
        z, off = zmt.compress(b"abc" * 1000, return_offsets=True)
        with self.assertRaises(ValueError):
            zmt.decompress_parallel(bytearray(z), [[0, 0], [len(z) + 10, -1]])
        self.assertEqual(zmt.decompress_parallel(np.frombuffer(z, np.uint8), off), b"abc" * 1000)


if __name__ == "__main__":
    unittest.main()

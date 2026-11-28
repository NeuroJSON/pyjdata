"""Coverage tests for jdata.neurojson (REST client and GUI) and jdata.__main__

Run:
    python -m unittest -v test.test_cov_neurojson

No network: urllib.request.urlopen is replaced by an in-memory router.  No display:
the neurojgui class is driven through a fake tkinter injected via sys.modules.
The download cache is redirected to a temporary folder.
"""

import io
import json
import os
import sys
import tempfile
import types
import unittest
import urllib.error
import urllib.request
import warnings
from contextlib import redirect_stdout, redirect_stderr
from unittest import mock

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import jdata.neurojson as nj
import jdata.jfile as jfm
import jdata.__main__ as jmain

try:
    import h5py  # noqa: F401

    HAVE_H5PY = True
except ImportError:
    HAVE_H5PY = False

try:
    import bjdata  # noqa: F401

    HAVE_BJDATA = True
except ImportError:
    HAVE_BJDATA = False

SERVER = "https://neurojson.io:7777/"


# ============================================================================
# fakes
# ============================================================================


class _Resp(object):
    def __init__(self, body, headers=None):
        self.body = body
        self.headers = headers or {}

    def read(self):
        return self.body

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


class Router(object):
    """urlopen replacement: the first route whose key is a prefix of the URL answers"""

    def __init__(self, routes):
        self.routes = routes
        self.calls = []

    def __call__(self, req, *a, **k):
        url = req.full_url if hasattr(req, "full_url") else req
        method = req.get_method() if hasattr(req, "get_method") else "GET"
        self.calls.append(
            (method, url, getattr(req, "data", None), dict(getattr(req, "headers", {})))
        )
        for prefix in sorted(self.routes, key=len, reverse=True):
            if url.startswith(prefix):
                ans = self.routes[prefix]
                if isinstance(ans, Exception):
                    raise ans
                if isinstance(ans, (dict, list)):
                    return _Resp(json.dumps(ans).encode(), {"Content-Type": "application/json"})
                return _Resp(ans if isinstance(ans, bytes) else ans.encode(), {"X": "1"})
        raise urllib.error.HTTPError(url, 404, "Not Found", {}, None)


class Widget(object):
    def __init__(self, *a, **k):
        self.items = []
        self.text = ""
        self.value = ""
        self.selected = []
        self.packed = False

    def pack(self, *a, **k):
        self.packed = True

    def pack_forget(self):
        self.packed = False

    def config(self, *a, **k):
        pass

    def bind(self, *a, **k):
        pass

    def yview(self, *a):
        pass

    def set(self, value=None, *a):
        self.value = value

    def get(self, *a):
        if a and self.items:
            return self.items[a[0]]
        return self.value

    def insert(self, index, value):
        if isinstance(self, Listbox):
            self.items.append(value)
        elif isinstance(self, Text):
            self.text = value + self.text
        else:
            self.value = str(value) + self.value

    def delete(self, *a):
        if isinstance(self, Listbox):
            self.items = []
            self.selected = []
        elif isinstance(self, Text):
            self.text = ""
        else:
            self.value = ""

    def curselection(self):
        return tuple(self.selected)

    def selection_set(self, i):
        self.selected = [i]

    def size(self):
        return len(self.items)

    # Tk root
    def title(self, *a):
        pass

    def geometry(self, *a):
        pass

    def mainloop(self):
        self.looped = True

    def update(self):
        pass

    def withdraw(self):
        pass

    def destroy(self):
        pass


class Listbox(Widget):
    pass


class Text(Widget):
    pass


def make_tk(askdirectory=""):
    tk = types.ModuleType("tkinter")
    for name in ("Tk", "Frame", "Button", "LabelFrame", "Label", "Entry", "Scrollbar"):
        setattr(tk, name, type(name, (Widget,), {}))
    tk.Listbox = Listbox
    tk.Text = Text
    for const in ("TOP", "X", "Y", "LEFT", "RIGHT", "RAISED", "BOTH", "END"):
        setattr(tk, const, const.lower())
    ttk = types.ModuleType("tkinter.ttk")
    ttk.Combobox = type("Combobox", (Widget,), {})
    msg = types.ModuleType("tkinter.messagebox")
    msg.calls = []
    for name in ("showerror", "showwarning", "showinfo"):
        setattr(msg, name, (lambda n: lambda *a: msg.calls.append((n,) + a))(name))
    fd = types.ModuleType("tkinter.filedialog")
    fd.askdirectory = lambda **k: askdirectory
    tk.ttk, tk.messagebox, tk.filedialog = ttk, msg, fd
    return {"tkinter": tk, "tkinter.ttk": ttk, "tkinter.messagebox": msg, "tkinter.filedialog": fd}


BIDS_DOC = {
    "_id": "ds1",
    "_rev": "1-a",
    "dataset_description.json": {"Name": "x", "BIDSVersion": "1.8.0"},
    "participants.tsv": {"participant_id": ["sub-01", "sub-02"], "age": [20, None]},
    "README": "hello",
    "MeshNode": [1],
    "sub-01": {
        "anat": {
            "a.json": {"k": 1},
            "b.json": {"_DataLink_": "$.sub-01.anat.a\\.json"},
            "c.bin": {"_DataLink_": SERVER + "att/c.bin"},
            "e.snirf": {"SNIRFData": {"formatVersion": "1.0", "nirs": {"x": 1}}},
            "f.snirf": {"SNIRFData": {}},
            "g.txt": "text",
            "i.json": {"plain": 1},
            "j.dat": [1, 2],
            "k.tsv": {"_DataLink_": ""},
        },
        "linked": {"_DataLink_": "$.sub-01.anat"},
        "external": {"_DataLink_": SERVER + "att/ext"},
        "empty": {"_DataLink_": ""},
    },
}


class NetCase(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory(prefix="pyjdata_cov_nj_")
        self.tmp = self._td.name
        self.cache = os.path.join(self.tmp, "cache")
        os.makedirs(self.cache)
        self._cwd = os.getcwd()
        os.chdir(self.tmp)
        self.patches = [
            mock.patch.dict(
                os.environ, {"HOME": os.path.join(self.tmp, "home"), "NEUROJSON_IO": ""}
            ),
            mock.patch.dict(jfm.__dict__, {"NEUROJSON_CACHE": self.cache}),
        ]
        for p in self.patches:
            p.start()
        self.out = io.StringIO()
        self._stdout = redirect_stdout(self.out)
        self._stdout.__enter__()

    def tearDown(self):
        self._stdout.__exit__(None, None, None)
        for p in reversed(self.patches):
            p.stop()
        os.chdir(self._cwd)
        self._td.cleanup()

    def route(self, routes):
        router = Router(routes)
        p = mock.patch.object(urllib.request, "urlopen", router)
        p.start()
        self.addCleanup(p.stop)
        return router

    def path(self, *names):
        return os.path.join(self.tmp, *names)


# ============================================================================
# neuroj
# ============================================================================


class TestNeuroj(NetCase):
    def test_list_info(self):
        r = self.route(
            {
                SERVER
                + "sys/registry": {"database": [{"id": "db1", "name": "Brain"}, {"id": "db2"}]},
                SERVER + "db1/_all_docs": {"rows": [{"id": "ds1"}, {"id": "_design/qq"}]},
                SERVER + "db1/ds1?revs_info": {"_revs_info": [{"rev": "1-a"}]},
                SERVER + "_dbs_info": [{"key": "db1"}],
                SERVER + "db1/": {"doc_count": 1},
            }
        )
        self.assertIsNone(nj.neuroj(""))
        self.assertEqual(nj.neuroj("list")["database"][0]["id"], "db1")
        self.assertEqual(nj.neuroj("list", "db1", limit=5, skip=1)["dataset"][0]["id"], "ds1")
        self.assertIn("limit=5", r.calls[-1][1])
        self.assertEqual(nj.neuroj("list", "db1", "ds1"), [{"rev": "1-a"}])
        self.assertEqual(nj.neuroj("info"), [{"key": "db1"}])
        self.assertEqual(nj.neuroj("info", "db1")["doc_count"], 1)
        res, url, raw = nj.neuroj("info", "db1", "ds1", None, "raw", True)
        self.assertIn("Content-Type", res)
        self.assertEqual(r.calls[-1][0], "HEAD")
        nj.neuroj(
            "info", "db1", "ds1", "file.nii", weboptions={"headers": {"A": "b"}, "auth": ("u", "p")}
        )
        self.assertIn("Authorization", r.calls[-1][3])
        res = nj.neuroj("find", "/brain/")
        self.assertEqual(res, [{"id": "db1", "name": "Brain"}])
        self.assertEqual(nj.neuroj("find", "db1", "/DS/"), ["ds1"])
        with self.assertRaises(ValueError):
            nj.neuroj("bogus")
        with self.assertRaises(ValueError):
            nj.neuroj("find")

    def test_find_and_write(self):
        r = self.route(
            {
                "https://neurojson.org/io/search.cgi": [{"dbname": "db1"}],
                SERVER + "db1/_find": '{"docs": []}',
                SERVER + "db1": '{"ok": true}',
            }
        )
        self.assertEqual(nj.neuroj("find", {"keyword": "x"}), [{"dbname": "db1"}])
        self.assertEqual(nj.neuroj("find", "db1", {"limit": 1}), '{"docs": []}')
        self.assertIn(b'"selector"', r.calls[-1][2])
        nj.neuroj("find", "db1", '{"selector": {}}')
        # regression: a plain dataset name left res unassigned (UnboundLocalError)
        with self.assertRaises(ValueError):
            nj.neuroj("find", "db1", "plain")
        self.assertEqual(nj.neuroj("put", "db1"), '{"ok": true}')
        self.assertEqual(r.calls[-1][0], "PUT")
        nj.neuroj(
            "put", "db1", "ds1", {"a": 1}, weboptions={"auth": ("u", "p"), "headers": {"H": "v"}}
        )
        self.assertEqual(r.calls[-1][0], "POST")
        fn = self.path("up.nii")
        with open(fn, "wb") as f:
            f.write(b"payload")
        nj.neuroj("put", "db1", "ds1", fn, filename="renamed.nii", weboptions={"auth": ("u", "p")})
        self.assertTrue(r.calls[-1][1].endswith("renamed.nii"))
        fn2 = self.path("noext")
        with open(fn2, "wb") as f:
            f.write(b"x")
        nj.neuroj("put", "db1", "ds1", fn2)
        for args in (("db1",), ("db1", "ds1"), ("db1", "ds1", "f.nii")):
            nj.neuroj("delete", *args)
            self.assertEqual(r.calls[-1][0], "DELETE")
        with self.assertRaises(ValueError):
            nj.neuroj("put")
        with self.assertRaises(ValueError):
            nj.neuroj("put", "db1", "ds1")
        with self.assertRaises(ValueError):
            nj.neuroj("delete")

    def test_http_errors(self):
        self.route(
            {
                SERVER + "e404": urllib.error.HTTPError(SERVER, 404, "Not Found", {}, None),
                SERVER + "eurl": urllib.error.URLError("offline"),
            }
        )
        for fn, args in (
            (nj._load_json_raw, (SERVER + "e404",)),
            (nj._load_json_raw, (SERVER + "eurl",)),
            (nj._load_json_header, (SERVER + "e404",)),
            (nj._load_json_header, (SERVER + "eurl",)),
            (nj._web_write, (SERVER + "e404", "x", {})),
            (nj._web_write, (SERVER + "eurl", b"x", {})),
        ):
            with self.assertRaises(ValueError):
                fn(*args)
        up = self.path("u.txt")
        with open(up, "w") as f:
            f.write("x")
        with self.assertRaises(ValueError):
            nj._web_upload(SERVER + "e404", up, {})
        with self.assertRaises(ValueError):
            nj._web_upload(SERVER + "eurl", up, {})

    def test_get(self):
        r = self.route(
            {
                SERVER + "db1/ds1": {"a": 1},
                SERVER + "db1/ds2": {"b": 2},
                SERVER + "db1/ds1/f.txt": "not json",
            }
        )
        self.assertEqual(nj.neuroj("get", "db1", "ds1"), {"a": 1})
        res, url, raw = nj.neuroj("get", "db1", "ds1", raw=True)
        self.assertEqual(json.loads(raw), {"a": 1})
        nj.neuroj("get", "db1", "ds2", rev="1-a")
        self.assertIn("rev=1-a", r.calls[-1][1])
        self.assertEqual(nj.neuroj("get", "db1", "ds1", "f.txt"), "not json")
        with mock.patch.object(nj, "jdlink", return_value={"direct": 1}):
            res, url, raw = nj.neuroj("get", "db1", "ds1", raw=True)
        self.assertEqual(json.loads(raw), {"direct": 1})
        with mock.patch.object(nj, "jdlink", return_value=(None, [None])):
            res, url, raw = nj.neuroj("get", "db1", "ds1", raw=True)
        self.assertEqual(raw, "")
        with self.assertRaises(ValueError):
            nj.neuroj("get", "db1")

    def test_export(self):
        self.route(
            {
                SERVER + "db1/bids": BIDS_DOC,
                SERVER + "db1/plain": {"x": 1, "dataset_description.json": {"Name": "n"}},
                SERVER + "att/": {"att": 1},
            }
        )
        exp = self.path("export")
        os.makedirs(exp)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = nj.neuroj("export", "db1", "bids", exportpath=exp)
        self.assertEqual(res["type"], "BIDS")
        root = os.path.join(exp, "bids")
        with open(os.path.join(root, "participants.tsv")) as f:
            self.assertEqual(f.read().splitlines()[0], "participant_id\tage")
        self.assertTrue(os.path.islink(os.path.join(root, "sub-01", "anat", "b.json")))
        self.assertTrue(os.path.exists(os.path.join(root, ".datainfo.json")))
        nj._export_data({"h.bin": b"bytes"}, root, "x", {}, None)
        with open(os.path.join(root, "h.bin"), "rb") as f:
            self.assertEqual(f.read(), b"bytes")
        res = nj.neuroj("export", "db1", "plain", exportpath=exp, rev="1-a")
        self.assertEqual(res["type"], "JSON")
        with mock.patch.object(nj, "jdlink", return_value={"x": 1}):
            res = nj.neuroj("export", "db1", "plain2", exportpath=exp)
        self.assertTrue(res["exportpath"].endswith("plain2.json"))
        nocache = self.path("broken.json")
        with open(nocache, "w") as f:
            f.write("{bad")
        with mock.patch.object(nj, "jdlink", return_value=(None, [nocache])):
            res = nj.neuroj("export", "db1", "plain3", exportpath=exp)
        self.assertTrue(res["exportpath"].endswith("plain3.json"))
        with mock.patch.object(nj, "jdlink", return_value=(None, self.path("noext"))):
            with open(self.path("noext"), "w") as f:
                f.write('{"q": 1}')
            res = nj.neuroj("export", "db1", "plain4", exportpath=exp)
        self.assertTrue(res["exportpath"].endswith("plain4.json"))
        with self.assertRaises(ValueError):
            nj.neuroj("export", "db1")
        with mock.patch.dict(sys.modules, make_tk("")):
            self.assertIsNone(nj.neuroj("export", "db1", "plain"))
        with mock.patch.dict(sys.modules, make_tk(exp)):
            self.assertEqual(nj.neuroj("export", "db1", "plain")["type"], "JSON")
        with mock.patch.dict(sys.modules, {"tkinter": None}):
            with self.assertRaises(ValueError):
                nj.neuroj("export", "db1", "plain")

    def test_export_helpers(self):
        out = self.path("h")
        os.makedirs(out)
        nj._save_struct_to_tsv({}, os.path.join(out, "none.tsv"))
        self.assertFalse(os.path.exists(os.path.join(out, "none.tsv")))
        nj._save_struct_to_tsv({"a": 1, "b": "x"}, os.path.join(out, "one.tsv"))
        with open(os.path.join(out, "one.tsv")) as f:
            self.assertEqual(f.read().splitlines(), ["a\tb", "1\tx"])
        nj._export_data([1], out, "x", {}, None)
        root = {"a": {"t.tsv": {"c": [1]}, "s": "str", "d": {"k": 1}, "b": b"x", "n": 5}}
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            for path, dest in (
                ("$.a.t\\.tsv", "o.tsv"),
                ("$.a.s", "o.txt"),
                ("$.a.d", "o.json"),
                ("$.a.b", "o.bin"),
                ("$.a.n", "o.num"),
                ("$.none", "o.none"),
            ):
                nj._resolve_internal(root, path, os.path.join(out, dest))
            nj._resolve_internal(
                root, "$.x", os.path.join(out, "nodir", "deeper", "f"), exportroot=None
            )
        self.assertTrue(any("Could not resolve" in str(x.message) for x in w))
        with open(os.path.join(out, "o.txt")) as f:
            self.assertEqual(f.read(), "str")
        with mock.patch.object(nj.os, "symlink", side_effect=OSError("no")):
            nj._resolve_internal(root, "$.a.s", os.path.join(out, "fb.txt"), exportroot=out)
        self.assertEqual(open(os.path.join(out, "fb.txt")).read(), "str")
        with open(os.path.join(out, "target"), "w") as f:
            f.write("t")
        with open(os.path.join(out, "lnk"), "w") as f:
            f.write("old")
        nj._create_link(os.path.join(out, "target"), os.path.join(out, "lnk"))
        self.assertTrue(os.path.islink(os.path.join(out, "lnk")))
        with mock.patch.object(nj.os, "symlink", side_effect=OSError("no")):
            nj._create_link(os.path.join(out, "target"), os.path.join(out, "copy"))
        self.assertFalse(os.path.islink(os.path.join(out, "copy")))
        with mock.patch.object(nj, "savesnirf", side_effect=RuntimeError, create=True), mock.patch(
            "jdata.jfile.savesnirf", side_effect=RuntimeError("bad")
        ):
            nj._export_data({"x.snirf": {"SNIRFData": {}}}, out, "x", {}, None)
        with open(os.path.join(out, "x.snirf")) as f:
            self.assertEqual(json.load(f), {"SNIRFData": {}})

    def test_convert_and_gui_cmd(self):
        inp = self.path("in")
        os.makedirs(os.path.join(inp, "ds1"))
        with open(os.path.join(inp, "ds1", "a.tsv"), "w") as f:
            f.write("a\n1\n")
        with open(os.path.join(inp, "ds1", "b.json"), "w") as f:
            f.write("{bad")
        res = nj.neuroj("convert", "db", "ds1", input=inp, output=self.path("out"))
        self.assertTrue(res["commands"])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res, api, raw = nj.neuroj(
                "convert",
                "db",
                "ds1",
                None,
                "input",
                inp,
                "output",
                self.path("out"),
                "run",
                True,
                "threads",
                1,
                "raw",
                True,
            )
        self.assertEqual(res["status"], "partial")
        # regression: the options neuroj passes as None broke every conversion
        self.assertIn("Errors: 1", self.out.getvalue())
        self.assertEqual(res["files_processed"], 1)
        with self.assertRaises(ValueError):
            nj.neuroj("convert")
        with self.assertRaises(ValueError):
            nj.neuroj("convert", input=inp)
        with mock.patch.dict(sys.modules, make_tk()):
            self.assertIsNone(nj.neuroj("gui"))


# ============================================================================
# neurojgui
# ============================================================================


class TestGui(NetCase):
    def setUp(self):
        NetCase.setUp(self)
        self.tk = make_tk()
        p = mock.patch.dict(sys.modules, self.tk)
        p.start()
        self.addCleanup(p.stop)
        self.gui = nj.neurojgui()
        self.gui.t0 = 0
        self.msg = self.tk["tkinter.messagebox"].calls

    def test_search(self):
        g = self.gui
        g.toggle_search()
        self.assertTrue(g.search_visible)
        for entry, value in (
            (g.search_keyword, "brain"),
            (g.search_dataset, "ds"),
            (g.search_subject, "01"),
            (g.search_age_min, "1.5"),
            (g.search_age_max, "x"),
            (g.search_task_name, "rest"),
            (g.search_session_name, "s1"),
        ):
            entry.value = value
        g.search_database.set("openneuro")
        g.search_gender.set("female")
        g.search_modality.set("anat")
        results = [
            {"dbname": "db1", "dsname": "ds1", "subj": "01"},
            {"dbname": "db1", "dsname": "ds1", "subj": "01"},
            {"dbname": "db2", "dsname": "ds9"},
            {"other": 1},
        ]
        r = self.route({"https://neurojson.org/io/search.cgi": results})
        g.do_search()
        url = r.calls[-1][1]
        for part in (
            "keyword=brain",
            "dbname=openneuro",
            "gender=f",
            "modality=anat",
            "agemin=00150",
            "task=rest",
        ):
            self.assertIn(part, url)
        self.assertNotIn("agemax", url)
        self.assertEqual(g.lsDb.items[0], g.get_icon_text("database", "db1"))
        self.assertEqual(g.search_subjects["db1/ds1"], ["01"])
        self.assertFalse(g.search_visible)
        g.search_age_min.value = "bad"
        g.search_age_max.value = "2"
        g.do_search()
        self.assertIn("agemax=00200", r.calls[-1][1])
        g.clear_search()
        self.assertEqual(g.search_limit.value, "25")
        self.route({"https://neurojson.org/io/search.cgi": []})
        g.do_search()
        self.assertEqual(g.txValue.text, "No results found")
        self.route({"https://neurojson.org/io/search.cgi": urllib.error.URLError("offline")})
        g.do_search()
        self.assertEqual(self.msg[-1][0], "showerror")

    def test_browse(self):
        g = self.gui
        self.route(
            {
                SERVER + "sys/registry": {"database": [{"id": "db1"}]},
                SERVER + "db1/_all_docs": {"rows": [{"id": "ds1"}, {"id": "_design/qq"}]},
                SERVER
                + "db1/ds1": {
                    "dataset_description.json": {"Name": "x"},
                    "a.b": {"c": [1, 2], "d": "s"},
                    "nii": {"NIFTIData": 1},
                    "m": {"MeshNode3D": 1},
                    "s": {"SNIRFData": 1},
                    "j": {"_ArraySize_": [1]},
                    "l": {"_DataLink_": "x"},
                    "v": 3,
                },
                SERVER + "db1/ds2": [1, 2],
            }
        )
        g.run()
        g.loaddb()
        self.assertEqual(len(g.lsDb.items), 1)
        g.loadds()  # nothing selected
        g.lsDb.selection_set(0)
        g.loadds()
        self.assertEqual(len(g.lsDs.items), 1)
        g.t0 = 0
        g.loaddsdata()
        self.assertIn("Loaded 8 keys", g.txValue.text, self.msg)
        g.t0 = 0
        g.lsJSON.selected = [1]
        g.expandjsontree()
        self.assertEqual(g.rootpath, "$.a\\.b")
        g.t0 = 0
        g.lsJSON.selected = [2]  # "d": a value
        g.expandjsontree()
        self.assertEqual(g.txValue.text, "s")
        g.t0 = 0
        g.lsJSON.selected = [1]  # "c": a list
        g.expandjsontree()
        self.assertIn("1", g.txValue.text)
        g.t0 = 0
        g.lsJSON.selected = [0]  # ".."
        g.expandjsontree()
        self.assertEqual(g.rootpath, "$")
        g.t0 = 0
        g.rootpath = "nodots"
        g.lsJSON.items = [g.get_icon_text("parent", "..")]
        g.lsJSON.selected = [0]
        g.expandjsontree()
        self.assertEqual(g.rootpath, "$")
        g.t0 = 0
        g.lsJSON.selected = []
        g.expandjsontree()
        g.t0 = 0
        g.lsJSON.items = [g.get_icon_text("data", "missing")]
        g.lsJSON.selected = [0]
        with mock.patch.object(nj, "jsonpath", side_effect=RuntimeError("bad")):
            g.expandjsontree()
        self.assertEqual(self.msg[-1][0], "showerror")
        g.t0 = time_now()
        g.expandjsontree()  # debounced
        g.loadds()
        g.loaddsdata()
        g.datasets = None
        g.expandjsontree()
        # other data shapes
        g.t0 = 0
        g.lsDs.items = [g.get_icon_text("data", "ds2")]
        g.lsDs.selected = [0]
        g.loaddsdata()
        self.assertIn("Dataset type", g.txValue.text)
        g.t0 = 0
        with mock.patch.object(nj, "neuroj", return_value=None):
            g.loaddsdata()
        self.assertIn("returned None", g.txValue.text)
        g.t0 = 0
        with mock.patch.object(nj, "neuroj", side_effect=RuntimeError("x")), redirect_stderr(
            io.StringIO()
        ):
            g.loaddsdata()
            g.loaddb()
            g.t0 = 0
            g.lsDb.selected = [0]
            g.loadds()
        self.assertEqual(len([m for m in self.msg if m[0] == "showerror"]), 4)
        g.t0 = 0
        g.lsDs.selected = []
        g.loaddsdata()

    def test_search_results_browse_and_export(self):
        g = self.gui
        g.search_datasets = {"db1": ["ds1"]}
        g.search_subjects = {"db1/ds1": ["01", "02"]}
        g.lsDb.items = [g.get_icon_text("database", "db1")]
        g.lsDb.selected = [0]
        g.loadds()
        self.assertEqual(g.lsDs.items, [g.get_icon_text("data", "ds1")])
        g.t0 = 0
        g.loaddsdata()
        self.assertIn("Showing 2 subjects", g.txValue.text)
        # export
        e = self.gui
        e.current_db = ""
        e.export_dataset()
        self.assertEqual(self.msg[-1][0], "showwarning")
        e.current_db = "db1"
        e.lsDs.selected = []
        e.current_ds = ""
        e.export_dataset()
        self.assertEqual(self.msg[-1][0], "showwarning")
        e.current_ds = "ds1"
        with mock.patch.object(nj, "neuroj", return_value={"exportpath": "/x"}):
            e.export_dataset()
        self.assertEqual(self.msg[-1][0], "showinfo")
        e.lsDs.selected = [0]
        with mock.patch.object(nj, "neuroj", side_effect=RuntimeError("x")), redirect_stderr(
            io.StringIO()
        ):
            e.export_dataset()
        self.assertEqual(self.msg[-1][0], "showerror")

    def test_detect(self):
        g = self.gui
        self.assertEqual(g.detect_data_type({}, ".."), "parent")
        self.assertEqual(g.detect_data_type(5, "k"), "data")
        self.assertEqual(g.detect_data_type({"_MeshNode_": 1}, "k"), "mesh")
        self.assertEqual(g.detect_data_type({"nirs": 1}, "k"), "snirf")
        self.assertEqual(g.detect_data_type({"x": 1}, "k"), "folder")
        self.assertEqual(g.get_icon_text("unknown", "t"), g.ICONS["data"] + " t")


def time_now():
    import time

    return time.time() + 1000


# ============================================================================
# python -m jdata
# ============================================================================


class TestMain(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory(prefix="pyjdata_cov_main_")
        self.tmp = self._td.name

    def tearDown(self):
        self._td.cleanup()

    def run_main(self, *argv):
        with mock.patch.object(sys, "argv", ["jdata"] + list(argv)), redirect_stdout(
            io.StringIO()
        ) as out:
            try:
                jmain.main()
                code = 0
            except SystemExit as e:
                code = e.code
        return code, out.getvalue()

    @unittest.skipUnless(HAVE_BJDATA, "bjdata not installed")
    def test_convert(self):
        src = os.path.join(self.tmp, "a.json")
        with open(src, "w") as f:
            json.dump({"a": [1, 2]}, f)
        code, out = self.run_main(src)
        self.assertEqual(code, 0)
        self.assertTrue(os.path.isfile(os.path.join(self.tmp, "a.jdb")))
        code, out = self.run_main(src)
        self.assertEqual(code, 1)
        self.assertIn("already exists", out)
        code, out = self.run_main("-f", src)
        self.assertEqual(code, 0)
        os.makedirs(os.path.join(self.tmp, "o"))
        code, out = self.run_main(
            os.path.join(self.tmp, "a.jdb"), "-O", os.path.join(self.tmp, "o")
        )
        self.assertEqual(code, 0)
        self.assertTrue(os.path.isfile(os.path.join(self.tmp, "o", "a.json")))
        # regression: the binary branch let this escape as a traceback
        code, out = self.run_main(
            os.path.join(self.tmp, "a.jdb"), "-O", os.path.join(self.tmp, "o")
        )
        self.assertEqual(code, 1)
        self.assertIn("already exists", out)
        code, out = self.run_main(os.path.join(self.tmp, "a.txt"))
        self.assertEqual(code, 1)
        self.assertIn("Unsupported", out)


if __name__ == "__main__":
    unittest.main()

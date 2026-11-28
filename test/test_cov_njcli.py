"""Coverage tests for jdata.njcli (the publishing CLI) and jdata.njprep (folder-to-JSON)

Run:
    python -m unittest -v test.test_cov_njcli

No network: CouchDB is replaced by an in-memory fake and urlopen is mocked.
"""

import gzip
import io
import json
import os
import shutil
import sys
import tempfile
import unittest
import urllib.error
import warnings
from contextlib import redirect_stdout, redirect_stderr
from unittest import mock

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import jdata.njcli as njcli
import jdata.njprep as njprep
import jdata.njcouch as njcouch
from jdata.njcas import CAS
from jdata.njcouch import CouchError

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


def _write(path, text, mode="w"):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, mode) as f:
        f.write(text)


def _quiet():
    return redirect_stdout(io.StringIO())


class TmpCase(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory(prefix="pyjdata_cov_njcli_")
        self.tmp = self._td.name

    def tearDown(self):
        self._td.cleanup()

    def path(self, *names):
        return os.path.join(self.tmp, *names)


# ============================================================================
# a fake CouchDB server
# ============================================================================


class FakeCouch(object):
    """Stands in for jdata.njcouch.CouchDB; behaviour is set by class attributes"""

    instances = []
    limit = None  # documents larger than this are refused
    fail_status = None  # push_file raises CouchError(fail_status) when set
    split_fail = False
    alive_answer = True
    existing = ("db1",)
    server_admin = True
    registry = {"database": [{"id": "known"}]}
    registry_error = False
    put_doc_error = False
    security_error = False

    def __init__(self, url, netrc_machine=None, timeout=None, retries=None):
        self.url = url
        self.pushed = []
        self.created = []
        self.designs = []
        type(self).instances.append(self)

    def push_file(self, db, ds, path, design=None, handler=None):
        if self.fail_status is not None:
            raise CouchError(self.fail_status, "boom")
        if self.split_fail and "_" in db:
            raise CouchError(500, "split failed")
        if self.limit is not None and os.path.getsize(path) > self.limit:
            raise CouchError(413, "document_too_large")
        self.pushed.append((db, ds))

    def alive(self):
        return self.alive_answer

    def session(self):
        return {"userCtx": {"name": "admin", "roles": ["_admin"]}}

    def db_exists(self, db):
        return db in self.existing

    def is_server_admin(self):
        return self.server_admin

    def create_db(self, db):
        self.created.append(db)

    def db_info(self, db):
        return {"doc_count": 3}

    def set_security(self, db, admins=None, members=None):
        if self.security_error:
            raise CouchError(403, "forbidden")

    def put_design(self, db, ddoc, name=None):
        self.designs.append((db, name))

    def warm_view(self, db, view, design=None):
        return {"view": view, "seconds": 0.1, "total": 5}

    def get_doc(self, db, doc):
        if self.registry_error:
            raise CouchError(404, "missing")
        return json.loads(json.dumps(self.registry))

    def put_doc(self, db, doc, body):
        if self.put_doc_error:
            raise CouchError(409, "conflict")
        self.saved = body


def _fake_couch(**attrs):
    cls = type("FakeCouchX", (FakeCouch,), dict(attrs))
    cls.instances = []
    return cls


# ============================================================================
# njcli
# ============================================================================


class TestNjcliConvert(TmpCase):
    def setUp(self):
        TmpCase.setUp(self)
        self.inp = self.path("in")
        _write(
            self.path("in", "ds001", "dataset_description.json"),
            '{"Name":"T","BIDSVersion":"1.8.0"}',
        )
        _write(self.path("in", "ds001", "participants.tsv"), "participant_id\tage\nsub-01\t20\n")
        _write(
            self.path("in", "ds001", "sub-01", "anat", "sub-01_T1w.json"), '{"RepetitionTime":2}'
        )
        _write(self.path("in", "ds001", "derivatives", "x", "a.json"), '{"a":1}')
        os.makedirs(self.path("in", "ds002"))
        os.makedirs(self.path("in", ".hidden"))
        self.out = self.path("out")
        self.cas = self.path("cas")

    def run_cli(self, *argv):
        with _quiet() as out, redirect_stderr(io.StringIO()) as err:
            code = njcli.main(list(argv))
        return code, out.getvalue() + err.getvalue()

    def test_convert_and_rerun(self):
        base = [
            "convert",
            "--input",
            self.inp,
            "--output",
            self.out,
            "--db",
            "db1",
            "--cas",
            self.cas,
            "--threads",
            "1",
        ]
        code, out = self.run_cli(*base)
        self.assertIn("2 written", out)
        code, out = self.run_cli(*(base + ["--ds", "ds001"]))
        self.assertEqual(code, 0)
        self.assertIn("1 unchanged", out)
        log = self.path("log.jsonl")
        aidir = self.path("ai")
        os.makedirs(aidir)
        code, out = self.run_cli(
            "convert",
            "--input",
            self.inp,
            "--output",
            self.out,
            "--db",
            "db1",
            "--cas",
            self.cas,
            "--threads",
            "1",
            "--verbose",
            "--log",
            log,
            "--max-doc",
            "1000000",
            "--cas-url",
            "https://example.com/cas",
            "--file-threads",
            "2",
            "--encode",
            "nii",
            "--encode-codec",
            "zlib",
            "--ai-summary",
            aidir,
            "--compress-level",
            "1",
            "--max-encode",
            "1000000",
            "--force",
        )
        self.assertEqual(code, 0, out)
        self.assertIn("2 written", out)
        self.assertTrue(os.path.isfile(os.path.join(self.out, "ds001", "doc.json")))
        self.assertTrue(os.path.isfile(os.path.join(self.out, "ds001", "derivatives.json")))
        with open(log) as f:
            self.assertEqual(len(f.readlines()), 2)
        code, out = self.run_cli(
            "convert",
            "--input",
            self.inp,
            "--output",
            self.out,
            "--db",
            "db1",
            "--cas",
            self.cas,
            "--threads",
            "1",
            "--ds",
            "ds001",
            "--force",
            "--no-split",
        )
        self.assertIn("1 written", out)

    def test_convert_process_pool(self):
        code, out = self.run_cli(
            "convert",
            "--input",
            self.inp,
            "--output",
            self.out,
            "--db",
            "db1",
            "--cas",
            self.cas,
            "--threads",
            "2",
            "--content-hash",
            "sha256",
        )
        self.assertEqual(code, 0, out)
        self.assertIn("2 written", out)

    def test_convert_errors(self):
        code, out = self.run_cli(
            "convert",
            "--input",
            self.inp,
            "--output",
            self.out,
            "--db",
            "d",
            "--ds",
            "nothere",
            "--cas",
            self.cas,
        )
        self.assertEqual(code, 1)
        self.assertIn("no datasets found", out)
        with mock.patch.dict(os.environ, {"NEUROJSON_CAS_ROOT": ""}):
            code, out = self.run_cli(
                "convert", "--input", self.inp, "--output", self.out, "--db", "d"
            )
        self.assertEqual(code, 1)
        self.assertIn("--cas or $NEUROJSON_CAS_ROOT", out)
        with mock.patch.object(njcli, "bids2json", side_effect=ValueError("bad dataset")):
            code, out = self.run_cli(
                "convert",
                "--input",
                self.inp,
                "--output",
                self.out,
                "--db",
                "d",
                "--cas",
                self.cas,
                "--threads",
                "1",
            )
        self.assertEqual(code, 1)
        self.assertIn("FAILED ds001: ValueError: bad dataset", out)

    def test_quiet_progress(self):
        names = ["ds%03d" % i for i in range(26)]
        for n in names:
            os.makedirs(self.path("many", n))
        code, out = self.run_cli(
            "convert",
            "--input",
            self.path("many"),
            "--output",
            self.out,
            "--db",
            "d",
            "--cas",
            self.cas,
            "--threads",
            "1",
        )
        self.assertEqual(code, 0)
        self.assertIn("[25/26]", out)
        self.assertIn("[26/26]", out)
        self.assertNotIn("[24/26]", out)


class TestNjcliPublish(TmpCase):
    def setUp(self):
        TmpCase.setUp(self)
        self.out = self.path("out")
        for ds, size in (("dsA", 50), ("dsB", 50)):
            doc = {"dataset_description.json": {"Name": ds}}
            for i in range(4):
                doc["sub-%02d" % i] = {"x": "y" * (size * (i + 1))}
            doc["sub-linked"] = {"_DataLink_": "https://x"}
            doc["scalar"] = 1
            _write(os.path.join(self.out, ds, "doc.json"), json.dumps(doc))
            _write(
                os.path.join(self.out, ds, "meta.json"),
                json.dumps(
                    {
                        "label": "1.0",
                        "stats": {"files": 3, "offloaded": [1]},
                        "errors": ["e"],
                        "version": {"SourceCommit": "abcdef1234567890"},
                    }
                ),
            )
        _write(os.path.join(self.out, "dsA", "derivatives.json"), "{}")
        _write(
            os.path.join(self.out, "dsA", "manifest.tsv"),
            "md5:%s\t5\tsub-01/a.nii\npayload\t1\tx\n" % ("a" * 32),
        )
        _write(os.path.join(self.out, "dsB", "meta.json"), "not json")
        os.makedirs(os.path.join(self.out, "dsC"))  # no doc.json: not published
        self.cas = self.path("cas")

    def push(self, couch, *extra):
        argv = [
            "push",
            "--output",
            self.out,
            "--db",
            "db1",
            "--server",
            "http://localhost:5984",
        ] + list(extra)
        with mock.patch.object(njcouch, "CouchDB", couch), _quiet() as out:
            code = njcli.main(argv)
        return code, out.getvalue()

    def test_push_ok_and_split_failure(self):
        couch = _fake_couch(split_fail=True)
        code, out = self.push(couch, "--verbose")
        self.assertEqual(code, 0)
        self.assertIn("2 pushed", out)
        self.assertIn("derivatives push failed", out)

    def test_push_trims(self):
        couch = _fake_couch(limit=600)
        code, out = self.push(couch, "--cas", self.cas, "--trim-factor", "0.9")
        self.assertEqual(code, 0, out)
        self.assertIn("trimmed", out)
        with open(os.path.join(self.out, "dsA", "doc.json")) as f:
            self.assertIn("_DataLink_", f.read())

    def test_push_failures(self):
        code, out = self.push(_fake_couch(limit=10))
        self.assertEqual(code, 1)
        self.assertIn("no --cas given", out)
        code, out = self.push(_fake_couch(fail_status=500))
        self.assertIn("FAILED 500", out)
        code, out = self.push(
            _fake_couch(fail_status=0, alive_answer=True), "--cas", self.cas, "--max-trim", "0"
        )
        self.assertIn("still too large after 0 trims", out)
        code, out = self.push(_fake_couch(limit=10), "--cas", self.cas, "--trim-factor", "0.01")
        self.assertIn("nothing left to trim", out)

    def test_production_guard(self):
        with redirect_stderr(io.StringIO()) as err:
            code = njcli.main(
                ["push", "--output", self.out, "--db", "d", "--server", "https://db.neurojson.io"]
            )
        self.assertEqual(code, 1)
        self.assertIn("refusing", err.getvalue())
        self.assertTrue(njcli._guard_production("https://neurojson.org", True))
        with redirect_stderr(io.StringIO()):
            self.assertEqual(
                njcli.main(
                    [
                        "deploy",
                        "--server",
                        "https://neurojson.io",
                        "--db",
                        "d",
                        "--design",
                        self.tmp,
                    ]
                ),
                1,
            )
            self.assertEqual(
                njcli.main(
                    ["views", "--server", "https://neurojson.io", "--db", "d", "--design", self.tmp]
                ),
                1,
            )

    def test_trim_helpers(self):
        cas = CAS(self.cas)
        docpath = os.path.join(self.out, "dsA", "doc.json")
        shed = njcli._trim_largest_subtree(docpath, cas, "db1", "dsA")
        self.assertEqual(shed["path"], "sub-03")
        while njcli._trim_largest_subtree(docpath, cas, "db1", "dsA"):
            pass
        self.assertIsNone(njcli._trim_largest_subtree(docpath, cas, "db1", "dsA"))
        cas.close()

    def _design(self):
        d = self.path("design")
        _write(os.path.join(d, "view_byname.js"), "function(doc){emit(doc._id,1)}")
        return d

    def deploy(self, couch, *extra):
        argv = [
            "deploy",
            "--server",
            "http://localhost:5984",
            "--db",
            "db1",
            "--split-db",
            "db1_derivative",
            "--design",
            self._design(),
        ] + list(extra)
        with mock.patch.object(njcouch, "CouchDB", couch), _quiet() as out, redirect_stderr(
            io.StringIO()
        ) as err:
            code = njcli.main(argv)
        return code, out.getvalue() + err.getvalue()

    def test_deploy(self):
        couch = _fake_couch()
        code, out = self.deploy(
            couch,
            "--admin",
            "u1",
            "--member",
            "u2",
            "--register",
            "--register-name",
            "N",
            "--register-datatype",
            "mri",
            "--warm",
        )
        self.assertEqual(code, 0, out)
        self.assertIn("db1_derivative", couch.instances[0].created)
        self.assertIn("registry updated", out)
        self.assertIn("rows=5", out)
        code, out = self.deploy(_fake_couch(server_admin=False))
        self.assertEqual(code, 2)
        self.assertIn("not a CouchDB", out)
        code, out = self.deploy(
            _fake_couch(
                existing=("db1", "db1_derivative"),
                security_error=True,
                registry={"database": [{"id": "db1"}, {"id": "db1_derivative"}]},
            ),
            "--admin",
            "u1",
            "--register",
        )
        self.assertIn("security unchanged (403)", out)
        self.assertIn("registry already lists", out)
        code, out = self.deploy(
            _fake_couch(existing=("db1", "db1_derivative"), registry_error=True), "--register"
        )
        self.assertIn("registry unavailable", out)
        code, out = self.deploy(
            _fake_couch(existing=("db1", "db1_derivative"), put_doc_error=True), "--register"
        )
        self.assertIn("registry NOT updated", out)

    def test_views(self):
        couch = _fake_couch()
        argv = [
            "views",
            "--db",
            "db1",
            "--design",
            self._design(),
            "--server",
            "http://localhost:5984",
            "--warm",
        ]
        with mock.patch.object(njcouch, "CouchDB", couch), _quiet() as out:
            self.assertEqual(njcli.main(argv), 0)
        self.assertIn("total_rows=5", out.getvalue())

    def test_cas_commands(self):
        cas = CAS(self.cas)
        digest, size = cas.put_bytes(b"hello world")
        cas.close()
        with _quiet() as out:
            self.assertEqual(njcli.main(["cas", "usage", "--cas", self.cas]), 0)
            self.assertEqual(njcli.main(["cas", "verify", "--cas", self.cas]), 0)
        self.assertIn("shared-inode fraction", out.getvalue())
        with mock.patch.object(CAS, "verify", return_value={"bad": [1]}), _quiet():
            self.assertEqual(njcli.main(["cas", "verify", "--cas", self.cas]), 1)
        with _quiet() as out:
            njcli.main(["cas", "usage", "--cas", self.path("emptycas")])
        self.assertNotIn("shared-inode", out.getvalue())

    def test_verify(self):
        cas = CAS(self.cas)
        digest, size = cas.put_bytes(b"payload")
        cas.close()
        doc = {
            "a": {"_DataLink_": "https://x?hash=sha256:%s" % digest},
            "b": [{"_DataLink_": "https://x?hash=sha256:%s" % ("0" * 64)}],
            "c": {"_DataLink_": "nohash"},
        }
        _write(os.path.join(self.out, "dsA", "doc.json"), json.dumps(doc))
        with _quiet() as out:
            code = njcli.main(
                [
                    "verify",
                    "--output",
                    self.out,
                    "--cas",
                    self.cas,
                    "--algo",
                    "sha256",
                    "--deep",
                    "--verbose",
                    "--ds",
                    "dsA",
                ]
            )
        self.assertEqual(code, 1)
        self.assertIn("1 link(s) not present", out.getvalue())
        self.assertIn("re-hashed", out.getvalue())
        bad = {
            "checked": 1,
            "ok": 0,
            "bad": [{"object": "a" * 64, "actual": "b" * 64}],
            "hardlinks": 0,
        }
        with mock.patch.object(CAS, "verify", return_value=bad), _quiet() as out:
            njcli.main(
                [
                    "verify",
                    "--output",
                    self.out,
                    "--cas",
                    self.cas,
                    "--algo",
                    "sha256",
                    "--deep",
                    "--ds",
                    "dsB",
                ]
            )
        self.assertIn("corrupt object", out.getvalue())
        with _quiet() as out:
            self.assertEqual(njcli.main(["verify", "--output", self.out]), 0)
        self.assertIn("2 dataset(s) checked", out.getvalue())

    def test_doi_and_report(self):
        with _quiet() as out:
            self.assertEqual(
                njcli.main(
                    ["doi", "--output", self.out, "--db", "db1", "--verbose", "--year", "2024"]
                ),
                0,
            )
        self.assertIn("wrote 2 datacite.json", out.getvalue())
        self.assertTrue(os.path.isfile(os.path.join(self.out, "dsA", "datacite.json")))
        with _quiet() as out:
            njcli.main(["doi", "--output", self.out, "--db", "db1", "--stdout", "--ds", "dsA"])
        self.assertIn('"titles"', out.getvalue())
        os.remove(os.path.join(self.out, "dsB", "meta.json"))
        with _quiet() as out:
            self.assertEqual(njcli.main(["report", "--output", self.out, "--max-doc", "100"]), 0)
        self.assertIn("2 datasets", out.getvalue())
        self.assertIn("abcdef123456", out.getvalue())


# ============================================================================
# njprep
# ============================================================================


class TestNjprep(TmpCase):
    def make_dataset(self):
        ds = self.path("in", "ds001")
        _write(os.path.join(ds, "dataset_description.json"), '{"Name":"T"}')
        _write(os.path.join(ds, "participants.tsv"), "participant_id\tage\n" + "sub-01\t20\n" * 50)
        _write(os.path.join(ds, "small.tsv"), "a\tb\n1\t2\n")
        _write(os.path.join(ds, "copy", "small.tsv"), "a\tb\n1\t2\n")  # duplicate content
        _write(os.path.join(ds, "big.tsv"), "a\tb\n" + "1\t2\n" * 100)
        _write(os.path.join(ds, "big2.tsv"), "a\tb\n" + "1\t2\n" * 100)  # duplicate of big
        with gzip.open(os.path.join(ds, "t.csv.gz"), "wt") as f:
            f.write("x,y\n1,2\n")
        _write(os.path.join(ds, "sub-01", "anat", "a.json"), '{"k": 1}')
        _write(os.path.join(ds, "sub-01", "anat", "b.json"), '{"k": 1}')
        _write(os.path.join(ds, "big.json"), json.dumps({"v": list(range(100))}))
        _write(os.path.join(ds, "big2.json"), json.dumps({"v": list(range(100))}))
        _write(os.path.join(ds, "dwi.bval"), "0 1000 1000\n")
        _write(os.path.join(ds, "dwi2.bval"), "0 1000 1000\n")
        _write(os.path.join(ds, "big.bvec"), " ".join(["1"] * 200) + "\n")
        _write(os.path.join(ds, "README"), "hello")
        _write(os.path.join(ds, "notes.txt"), "text")
        _write(os.path.join(ds, "img.png"), b"\x89PNG\r\n" + b"0" * 20, "wb")
        _write(os.path.join(ds, "img2.png"), b"\x89PNG\r\n" + b"0" * 20, "wb")
        _write(os.path.join(ds, "data.xyz"), "raw")
        _write(os.path.join(ds, "empty.dat"), "")
        _write(os.path.join(ds, ".git", "config"), "x")
        os.symlink(
            "../.git/annex/objects/xx/MD5E-s1234--abc.nii.gz", os.path.join(ds, "annexed.nii.gz")
        )
        os.symlink("/nonexistent/target", os.path.join(ds, "broken.dat"))
        if HAVE_BJDATA:
            from jdata.jfile import saveb

            saveb({"a": np.arange(3)}, os.path.join(ds, "small.bjd"))
            saveb({"a": np.arange(500.0)}, os.path.join(ds, "big.jdb"), compression=None)
            shutil.copy(os.path.join(ds, "big.jdb"), os.path.join(ds, "big2.jdb"))
        from jdata.jnifti import savenifti

        savenifti(
            np.arange(24, dtype=np.uint8).reshape(2, 3, 4),
            os.path.join(ds, "sub-01", "anat", "t1.nii"),
        )
        shutil.copy(os.path.join(ds, "sub-01", "anat", "t1.nii"), os.path.join(ds, "t1copy.nii"))
        if HAVE_SCIPY:
            from scipy.io import savemat

            savemat(os.path.join(ds, "small.mat"), {"a": np.ones(3)})
            savemat(os.path.join(ds, "big.mat"), {"a": np.ones(400)})
            savemat(os.path.join(ds, "big2.mat"), {"a": np.ones(400)})
        if HAVE_H5PY:
            from jdata.h5 import snirfcreate
            from jdata.jfile import savesnirf

            s = snirfcreate(
                data={
                    "dataTimeSeries": np.random.rand(3),
                    "time": np.arange(3.0),
                    "measurementList": {"sourceIndex": 1},
                },
                probe={"wavelengths": np.arange(1100.0)},
            )
            savesnirf(s, os.path.join(ds, "x.snirf"))
            shutil.copy(os.path.join(ds, "x.snirf"), os.path.join(ds, "y.snirf"))
        return ds

    def test_dataset2json(self):
        self.make_dataset()
        out = self.path("out")
        os.makedirs(os.path.join(out, ".hash", "ds001"))
        opts = dict(max_tsv=100, max_json=200, max_bjson=100, max_bvec=100, max_mat=1000)
        with _quiet(), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = njprep.dataset2json(
                self.path("in"), out, "db", "ds001", convert=True, threads=1, **opts
            )
        self.assertEqual(res["status"], "success", res["errors"])
        self.assertTrue(os.path.isfile(os.path.join(out, "ds001.json")))
        with open(os.path.join(out, "ds001.json")) as f:
            merged = json.load(f)
        self.assertIn("sub-01", merged)
        # the second copy of duplicated content is a link to the first
        dup = os.path.join(out, "ds001", "copy", "small.tsv.json")
        with open(dup) as f:
            self.assertIn("_DataLink_", json.load(f))
        with open(os.path.join(out, "ds001", "annexed.nii.gz.json")) as f:
            self.assertIn("size=1234", json.load(f)["_DataLink_"])
        with open(os.path.join(out, "ds001", "broken.dat.json")) as f:
            self.assertEqual(json.load(f)["_DataLink_"], "symlink:/nonexistent/target")
        with open(os.path.join(out, "ds001", "empty.dat.json")) as f:
            self.assertEqual(json.load(f), [])
        self.assertTrue(os.path.isfile(os.path.join(out, "ds001", "t1copy.nii.jnii")))
        with open(os.path.join(out, "ds001", "sub-01", "anat", "t1.nii.json")) as f:
            self.assertIn("_DataLink_", json.load(f))
        if HAVE_H5PY:
            with open(os.path.join(out, "ds001", "x.snirf.json")) as f:
                self.assertIn("_DataLink_", json.load(f)["nirs"]["probe"]["wavelengths"])
        # already converted: skipped
        with _quiet() as o:
            res = njprep.dataset2json(self.path("in"), out, "db", "ds001", convert=True)
        self.assertIn("already converted", o.getvalue())

    def test_threads_fallback_and_errors(self):
        ds = self.path("in", "ds002")
        _write(os.path.join(ds, "a.tsv"), "a\tb\n1\t2\n")
        _write(os.path.join(ds, "b.json"), "{not json")
        _write(os.path.join(ds, "c.tsv"), "a\tb\n" + "1\t2\n" * 50)
        out = self.path("out")
        with _quiet(), warnings.catch_warnings(), mock.patch.dict(
            os.environ, {"NJPREP_MAX_TSV": "10"}
        ):
            warnings.simplefilter("ignore")
            res = njprep.dataset2json(
                self.path("in"),
                out,
                None,
                "*",
                convert=True,
                threads=2,
                fallback_url="https://fb/%DB%/%DS%",
                attach_url="https://att/{db}/{ds}/{file}",
            )
        self.assertEqual(res["status"], "partial")
        self.assertEqual(len(res["errors"]), 1)
        with open(os.path.join(out, "ds002", "c.tsv.json")) as f:
            self.assertTrue(json.load(f)["_DataLink_"].startswith("https://fb/ds002/ds002"))
        with _quiet(), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = njprep.dataset2json(
                self.path("in"), self.path("out2"), "db", "ds002", convert=True, threads=1
            )
        self.assertEqual(len(res["errors"]), 1)

    def test_dry_run_and_single_file(self):
        os.makedirs(self.path("in", "dsA"))
        os.makedirs(self.path("in", "dsB"))
        res = njprep.dataset2json(self.path("in"), self.path("out"), "db")
        self.assertEqual(len(res["commands"]), 6)
        res = njprep.dataset2json(self.path("in"), self.path("out"), "db", "dsA dsB")
        self.assertEqual(len(res["commands"]), 6)
        res = njprep.dataset2json(self.path("in"), self.path("out"), "db", "dsA", filename="x.tsv")
        self.assertEqual(res["commands"], ["convert_file(db, dsA, x.tsv)"])
        fp = self.path("in", "dsA", "x.tsv")
        _write(fp, "a\n1\n")
        with _quiet():
            res = njprep.dataset2json(
                self.path("in"), self.path("out"), "db", "dsA", filename=fp, convert=True
            )
        self.assertEqual(res["files_processed"], 1)
        bad = self.path("in", "dsA", "bad.json")
        _write(bad, "{not json")
        with _quiet():
            res = njprep.dataset2json(
                self.path("in"), self.path("out"), "db", "dsA", filename=bad, convert=True
            )
        self.assertEqual(res["status"], "error")

    def test_convert_file_edges(self):
        cfg = njprep._build_config({})
        inp = self.path("in")
        os.makedirs(self.path("in", "ds", "sub"))
        with _quiet():
            njprep._convert_file(
                inp, self.path("out"), "db", "ds/", self.path("in", "ds", "sub"), cfg
            )
        self.assertFalse(os.path.exists(self.path("out", "ds", "sub.json")))
        with mock.patch.dict(sys.modules, {"scipy.io": None}), _quiet() as o:
            njprep._convert_mat(self.path("x.mat"), "o", "r", "ds", "h", 1, cfg, "u", self.tmp)
        self.assertIn("scipy not available", o.getvalue())

    def test_helpers(self):
        self.assertEqual(
            njprep._to_serializable(
                {"a": np.arange(2), "b": (np.int64(1), np.float32(2.5)), "c": np.bool_(True)}
            ),
            {"a": [0, 1], "b": [1, 2.5], "c": True},
        )
        self.assertEqual(njprep._get_extension("A.NII.GZ"), ".nii.gz")
        self.assertEqual(njprep._get_extension("a.json"), ".json")
        self.assertTrue(njprep._has_ext("a.TSV", [".tsv"]))
        self.assertTrue(njprep._is_text_file("LICENSE.txt"))
        self.assertEqual(njprep._url_encode("a b/c"), "a%20b%2Fc")
        self.assertEqual(
            njprep._finalize_result(
                {"errors": ["x"], "datasets_processed": [], "files_processed": 0}
            )["status"],
            "error",
        )

    def test_export_file(self):
        out = self.path("exp")
        from jdata.csvtsv import encode_enum_column

        enc = encode_enum_column(["a", "a", "a"])
        njprep._export_file(os.path.join(out, "t.tsv"), {"c": enc, "d": [1, 2, 3]})
        with open(os.path.join(out, "t.tsv")) as f:
            self.assertEqual(f.read(), "c\td\na\t1\na\t2\na\t3\n")
        njprep._export_file(os.path.join(out, "e.tsv"), [])
        njprep._export_file(os.path.join(out, "s.tsv"), "raw text")
        njprep._export_file(os.path.join(out, "t.csv"), {"c": [1]})
        njprep._export_file(os.path.join(out, "s.csv"), "")
        njprep._export_file(os.path.join(out, "x.json"), {"a": np.int64(1)})
        njprep._export_file(os.path.join(out, "r.md"), "markdown")
        njprep._export_file(os.path.join(out, "b.bin"), b"\x00\x01")
        njprep._export_file(os.path.join(out, "o.dat"), [1, 2])
        with open(os.path.join(out, "b.bin"), "rb") as f:
            self.assertEqual(f.read(), b"\x00\x01")
        with open(os.path.join(out, "o.dat")) as f:
            self.assertEqual(json.load(f), [1, 2])
        with open(os.path.join(out, "s.csv")) as f:
            self.assertEqual(f.read(), "")

    def test_datalinks(self):
        out = self.path("exp", "ds")
        _write(os.path.join(out, "dataset_description.json"), "{}")
        target = os.path.join(out, "sub-01", "a.json")
        _write(target, "{}")
        link = os.path.join(out, "sub-02", "a.json")
        _write(link, "old")
        njprep._export_file(link, {"_DataLink_": "$.sub-01.a\\.json"}, rootdata={"x": 1})
        self.assertTrue(os.path.islink(link))
        self.assertEqual(os.path.realpath(link), os.path.realpath(target))
        # no dataset_description.json above: walks up to the root
        lone = self.path("lone", "f.json")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            njprep._export_file(lone, {"_DataLink_": "$.a.b"}, rootdata={"x": 1})
        with mock.patch.object(
            njprep.os, "symlink", side_effect=OSError("no symlinks")
        ), warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            njprep._resolve_datalink("$.a", self.path("lone", "g.json"), {"x": 1})
            njprep._resolve_datalink("symlink:/x", self.path("lone", "h"), None)
        self.assertTrue(any("Could not create symlink" in str(x.message) for x in w))
        sl = self.path("lone", "s")
        _write(sl, "x")
        njprep._resolve_datalink("symlink:/some/target", sl)
        self.assertEqual(os.readlink(sl), "/some/target")
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            njprep._resolve_datalink("$.a", self.path("lone", "k"), None)
            njprep._resolve_datalink("ftp://x", self.path("lone", "k"), None)
        self.assertEqual(len([x for x in w if "Unknown _DataLink_" in str(x.message)]), 2)

    def test_download(self):
        class Resp(object):
            def __init__(self, data):
                self.data = data

            def read(self):
                return self.data

            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

        import urllib.request

        with mock.patch.object(urllib.request, "urlopen", return_value=Resp(b"\x00bin")), _quiet():
            njprep._resolve_datalink("https://x/f.nii:$.NIFTIData", self.path("d", "f.nii"))
            njprep._resolve_datalink("https://x/f.txt", self.path("d", "f.txt"))
        with open(self.path("d", "f.nii"), "rb") as f:
            self.assertEqual(f.read(), b"\x00bin")
        with open(self.path("d", "f.txt")) as f:
            self.assertEqual(f.read(), "\x00bin")
        errors = [
            urllib.error.HTTPError("https://x", 404, "Not Found", {}, None),
            urllib.error.URLError("offline"),
            RuntimeError("other"),
        ]
        for err in errors:
            with mock.patch.object(
                urllib.request, "urlopen", side_effect=err
            ), _quiet(), warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always")
                njprep._download_file("https://x/f.txt", self.path("d", "g.txt"))
            self.assertTrue(any("downloading" in str(x.message) for x in w))

    def test_merge_errors(self):
        folder = self.path("m", "ds")
        _write(os.path.join(folder, "sub-01", "good.json"), '{"a":1}')
        _write(os.path.join(folder, "sub-01", "bad.json"), "{bad")
        _write(os.path.join(folder, "sub-01", "skip.txt"), "x")
        _write(os.path.join(folder, ".hidden", "a.json"), "{}")
        _write(os.path.join(folder, "top.json"), "{bad")
        _write(os.path.join(folder, ".dot.json"), "{}")
        with _quiet(), warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            njprep._mergejson(folder)
            njprep._bids2json(self.path("m"), "ds")
        self.assertEqual(len([x for x in w if "Error reading" in str(x.message)]), 2)
        with open(os.path.join(folder, "sub-01.json")) as f:
            self.assertEqual(json.load(f), {"good": {"a": 1}})


if __name__ == "__main__":
    unittest.main()

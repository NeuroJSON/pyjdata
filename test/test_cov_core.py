"""Coverage tests for the core pyjdata modules: jdata.jdata, jdata.jfile, jdata.h5, jdata.csvtsv

Run:
    python -m unittest -v test.test_cov_core

No network access: urllib.request.urlopen is replaced by a fake, and the
download cache is redirected to a temporary folder.
"""

import base64
import gzip
import io
import json
import lzma
import os
import sys
import tempfile
import types
import unittest
import warnings
import zlib
from collections import OrderedDict
from contextlib import redirect_stdout
from unittest import mock

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import jdata as jd
import jdata.jdata as jdm
import jdata.jfile as jfm
import jdata.csvtsv as csvm

try:
    import h5py  # noqa: F401

    HAVE_H5PY = True
except ImportError:
    HAVE_H5PY = False

try:
    import lz4.block  # noqa: F401
    import lz4.frame  # noqa: F401

    HAVE_LZ4 = True
except ImportError:
    HAVE_LZ4 = False

try:
    import blosc2  # noqa: F401

    HAVE_BLOSC2 = True
except ImportError:
    HAVE_BLOSC2 = False

try:
    import bjdata  # noqa: F401

    HAVE_BJDATA = True
except ImportError:
    HAVE_BJDATA = False

try:
    import scipy.sparse  # noqa: F401

    HAVE_SCIPY = True
except ImportError:
    HAVE_SCIPY = False


def _fake_zstandard():
    """A stand-in zstandard module (zlib inside) to drive the zstd code paths"""
    mod = types.ModuleType("zstandard")

    class ZstdCompressor(object):
        def __init__(self, level=3):
            self.level = level

        def compress(self, buf):
            return zlib.compress(bytes(buf))

    class ZstdDecompressor(object):
        def decompress(self, buf, max_output_size=None):
            return zlib.decompress(bytes(buf))

    mod.ZstdCompressor = ZstdCompressor
    mod.ZstdDecompressor = ZstdDecompressor
    return mod


class _FakeResponse(object):
    def __init__(self, data):
        self._data = data

    def read(self):
        return self._data


class TmpCase(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory(prefix="pyjdata_cov_core_")
        self.tmp = self._td.name

    def tearDown(self):
        self._td.cleanup()

    def path(self, name):
        return os.path.join(self.tmp, name)


# ============================================================================
# jdata.jdata
# ============================================================================


class TestJDataCodecs(unittest.TestCase):
    def test_lzma_bad_size_fallback(self):
        raw = np.arange(100, dtype=np.float64).tobytes()
        blob = bytearray(lzma.compress(raw, lzma.FORMAT_ALONE))
        blob[5:13] = (len(raw) + 1000).to_bytes(8, "little")  # a size the stream does not end at
        self.assertEqual(jdm._decompress_data(bytes(blob), "lzma"), raw)

    @unittest.skipUnless(HAVE_LZ4, "lz4 not installed")
    def test_lz4_block_and_frame(self):
        raw = b"abcabcabc" * 50
        blk = jdm._compress_data(raw, {"compression": "lz4"})
        self.assertEqual(jdm._decompress_data(blk, "lz4", rawsize=len(raw)), raw)
        # (no size, as a step inside several codecs: decoded into a buffer that grows)
        self.assertEqual(jdm._decompress_data(blk, "lz4"), raw)
        frame = lz4.frame.compress(raw)
        self.assertEqual(jdm._decompress_data(frame, "lz4"), raw)

    @unittest.skipUnless(HAVE_LZ4, "lz4 not installed")
    def test_lz4encode_decode(self):
        # regression: lz4encode called the nonexistent lz4.compress
        a = np.arange(20, dtype=np.int32)
        z = jdm.lz4encode(a)
        self.assertEqual(jdm.lz4decode(z), a.tobytes())
        self.assertEqual(jdm.lz4decode(jdm.lz4encode(b"xyz")), b"xyz")

    def test_lz4_missing(self):
        with mock.patch.dict(sys.modules, {"lz4": None, "lz4.frame": None, "lz4.block": None}):
            with self.assertRaises(Exception):
                jdm.lz4encode(b"x")
            with self.assertRaises(Exception):
                jdm.lz4decode(b"x")
            with self.assertRaises(Exception):
                jdm.encode(np.zeros(5), compression="lz4")

    def test_zstd_paths(self):
        raw = np.arange(400, dtype=np.float64).tobytes()
        with mock.patch.dict(sys.modules, {"zstandard": _fake_zstandard()}):
            z = jdm._compress_data(raw, {"compression": "zstd"})
            self.assertEqual(jdm._decompress_data(z, "zstd"), raw)
            self.assertEqual(jdm._decompress_data(z, "zstd", rawsize=len(raw)), raw)
            z2, off = jdm._compress_data(raw, {"compression": "zstd"}, return_offsets=True)
            self.assertIsNone(off)
            a = np.arange(400.0)
            enc = jd.encode(a, compression="zstd")
            self.assertEqual(enc["_ArrayZipType_"], "zstd")
            np.testing.assert_array_equal(jd.decode(enc), a)
        with mock.patch.dict(sys.modules, {"zstandard": None}):
            with self.assertRaises(ImportError):
                jdm._compress_data(raw, {"compression": "zstd"})
            with self.assertRaises(ImportError):
                jdm._decompress_data(b"x", "zstd")
            with self.assertRaises(Exception):
                jd.encode(np.zeros(5), compression="zstd")

    def test_blosc2_missing(self):
        with mock.patch.dict(sys.modules, {"blosc2": None}):
            with self.assertRaises(Exception):
                jd.encode(np.zeros(5), compression="blosc2zstd")

    def test_lzma_missing(self):
        with mock.patch.dict(sys.modules, {"lzma": None, "backports": None}):
            with self.assertRaises(Exception):
                jd.encode(np.zeros(5), compression="lzma")

    @unittest.skipUnless(HAVE_BLOSC2, "blosc2 not installed")
    def test_blosc2_roundtrip(self):
        a = np.arange(1000, dtype=np.float32).reshape(10, 100)
        for codec in ("blosc2blosclz", "blosc2lz4", "blosc2lz4hc", "blosc2zlib", "blosc2zstd"):
            enc = jd.encode(a, compression=codec, base64=True)
            np.testing.assert_array_equal(jd.decode(enc, base64=True), a)
        raw = a.tobytes()
        z, off = jdm._compress_data(raw, {"compression": "blosc2lz4"}, return_offsets=True)
        self.assertIsNone(off)
        self.assertEqual(jdm._decompress_data(z, "blosc2lz4"), raw)

    def test_misc_codecs(self):
        raw = b"0123456789" * 30
        # "base64" is a codec like the others (its output: the Base64 text); "identity" copies
        self.assertEqual(jdm._compress_data(raw, {"compression": "base64"}), base64.b64encode(raw))
        self.assertEqual(
            jdm._compress_data(raw, {"compression": "base64"}, return_offsets=True), (base64.b64encode(raw), None)
        )
        self.assertEqual(jdm._compress_data(raw, {"compression": "identity"}), raw)
        self.assertEqual(jdm._compress_data(raw, {"compression": "none"}), raw)
        self.assertEqual(
            jdm._compress_data(raw, {"compression": "none"}, return_offsets=True), (raw, None)
        )
        self.assertEqual(jdm._decompress_data(raw, "base64"), raw)
        z, off = jdm._compress_data(raw, {"compression": "lzma"}, return_offsets=True)
        self.assertIsNone(off)
        self.assertEqual(jdm._decompress_data(z, "lzma"), raw)
        g, off = jdm._compress_data(raw, {"compression": "gzip"}, return_offsets=True)
        self.assertEqual(gzip.decompress(g), raw)
        # threaded gzip (zlibmt)
        big = np.arange(300000, dtype=np.int32).tobytes()
        g2, off2 = jdm._compress_data(
            big, {"compression": "gzip", "nthread": 2}, return_offsets=True
        )
        self.assertEqual(gzip.decompress(g2), big)
        self.assertEqual(jdm._decompress_data(g2, "gzip", {"nthread": 2}, off2), big)
        g3 = jdm._compress_data(big, {"compression": "gzip", "nthread": 2})
        self.assertEqual(gzip.decompress(g3), big)
        # a wrong block index falls back to a serial inflate
        z4, off4 = jdm._compress_data(
            big, {"compression": "zlib", "nthread": 2}, return_offsets=True
        )
        bad = [[0, 0], [10, 100], [20, 200], [len(z4), len(big)]]
        self.assertEqual(jdm._decompress_data(z4, "zlib", {"nthread": 2}, bad), big)

    def test_helper_functions(self):
        self.assertEqual(jdm.lzmadecode(jdm.lzmaencode(b"hello" * 10)), b"hello" * 10)
        self.assertEqual(jdm.gzipdecode(jdm.gzipencode(b"hi")), b"hi")
        self.assertEqual(jdm.zlibdecode(jdm.zlibencode(b"hi")), b"hi")
        self.assertEqual(jdm.base64decode(jdm.base64encode(b"hi")), b"hi")
        self.assertEqual(jdm.jdatadecode(jdm.jdataencode([1.5])), [1.5])


class TestJDataChunks(unittest.TestCase):
    def test_chunk_shape(self):
        a = np.zeros((4, 5))
        self.assertIsNone(jdm._chunk_shape(None, a))
        self.assertIsNone(jdm._chunk_shape(False, a))
        with self.assertRaises(ValueError):
            jdm._chunk_shape("big", a)
        self.assertIsNone(jdm._chunk_shape("auto", a))
        self.assertEqual(jdm._chunk_shape(np.int64(3), a), [3])
        self.assertIsNone(jdm._chunk_shape([], a))
        with self.assertRaises(ValueError):
            jdm._chunk_shape([0], a)
        with self.assertRaises(ValueError):
            jdm._chunk_shape([1, 1, 1], a)
        self.assertEqual(jdm._chunk_shape([2], a), [2])
        self.assertEqual(jdm._chunk_shape([2, 9], a), [2, 5])
        self.assertEqual(jdm._chunk_shape([3], a), [3])
        self.assertEqual(jdm._chunk_shape([3, 2], np.zeros((4, 5, 6))), [3, 2, 6])

    def test_chunked_roundtrip_threads(self):
        a = np.arange(400, dtype=np.float64).reshape(20, 20)
        enc = jd.encode(a, chunks=[7, 9], nthread=2, shuffle=True, base64=True)
        self.assertIn("_ArrayChunks_", enc)
        self.assertIn("_ArrayShuffle_", enc)
        np.testing.assert_array_equal(jd.decode(enc, base64=True, nthread=2), a)
        enc = jd.encode(a, chunks=50, compression="zlib")
        np.testing.assert_array_equal(jd.decode(enc), a)
        c = a + 1j * a
        enc = jd.encode(c, chunks=[5, 5])
        np.testing.assert_array_equal(jd.decode(enc), c)

    def test_special_chunks(self):
        # number, null (fill value), typed array and list chunks, 1-D segments
        d = {
            "_ArrayType_": "double",
            "_ArraySize_": [6],
            "_ArrayZipType_": "zlib",
            "_ArrayZipSize_": [1, 6],
            "_ArrayChunks_": [2],
            "_ArrayZipData_": [5, None, [1, "_NaN_"]],
        }
        out = jd.decode(d)
        self.assertEqual(out[:3].tolist(), [5.0, 5.0, 0.0])
        self.assertTrue(np.isnan(out[5]))
        d["_ArrayFillValue_"] = 9
        d["_ArrayZipData_"] = [np.array([1.0, 2.0], dtype=np.float32), None, [3, 4]]
        out = jd.decode(d)
        self.assertEqual(out[0], 1.0)
        self.assertTrue(np.isnan(out[2]))  # fill value as missing
        d["_ArrayZipData_"] = [1, 2]
        with self.assertRaises(ValueError):
            jd.decode(d)

    def test_tiles_colmajor_and_zipsize(self):
        d = {
            "_ArrayType_": "int32",
            "_ArraySize_": [2, 3],
            "_ArrayOrder_": "c",
            "_ArrayZipType_": "zlib",
            "_ArrayChunks_": [2, 2],
            "_ArrayZipData_": [1, 2],
        }
        out = jd.decode(d)
        self.assertEqual(out.shape, (2, 3))
        self.assertEqual(out[:, 2].tolist(), [2, 2])
        d["_ArrayZipData_"] = [1]
        with self.assertRaises(ValueError):
            jd.decode(d)
        # tiles of _ArrayZipSize_ (a sparse array)
        sp = {
            "_ArrayType_": "double",
            "_ArraySize_": [3, 3],
            "_ArrayIsSparse_": True,
            "_ArrayZipType_": "zlib",
            "_ArrayZipSize_": [3, 2],
            "_ArrayChunks_": [3, 1],
            "_ArrayZipData_": [[1, 2, 5], [3, 3, 7]],
        }
        if HAVE_SCIPY:
            m = jd.decode(sp).toarray()
            self.assertEqual(m[0, 1], 5.0)
            self.assertEqual(m[2, 2], 7.0)

    def test_big_endian_and_fill(self):
        a = np.arange(4, dtype=">f8")
        d = {
            "_ArrayType_": "double",
            "_ArraySize_": [4],
            "_ArrayZipType_": "zlib",
            "_ArrayZipEndian_": "big",
            "_ArrayZipData_": zlib.compress(a.tobytes()),
            "_ArrayFillValue_": 2.0,
        }
        out = jd.decode(d)
        self.assertEqual(out[1], 1.0)
        self.assertTrue(np.isnan(out[2]))


class TestJDataDecodeEdges(unittest.TestCase):
    def test_flags_and_dims(self):
        self.assertTrue(jdm._flag([True]))
        self.assertTrue(jdm._flag(np.array([1])))
        self.assertFalse(jdm._flag(np.array([])))
        self.assertIsNone(jdm._dims(None))
        self.assertEqual(jdm._dims(np.array([2.0, 3.0]).tobytes()), [2, 3])

    def test_payload_forms(self):
        self.assertEqual(jdm._payload(np.array([1, 2], dtype=np.uint8), {}, "zlib"), b"\x01\x02")
        self.assertEqual(jdm._payload([1, 258], {}, "zlib"), b"\x01\x02")
        # in JSON (base64=True) a payload is Base64 text, decoded here, unless the codec's output
        # is text ("base64": the codec decodes it)
        self.assertEqual(jdm._payload("aGk=", {"base64": True}, "zlib"), b"hi")
        self.assertEqual(jdm._payload("aGk=", {"base64": True}, "base64"), b"aGk=")
        # the "base64" codec in JSON: Base64 once; a payload encoded twice (earlier jdai) too
        d = {"_ArrayZipType_": "base64"}
        self.assertEqual(jdm._inflate("YUdrPQ==", d, {"base64": True}, 2), b"hi")
        self.assertEqual(jdm._inflate("aGk=", d, {"base64": True}, 2), b"hi")
        self.assertEqual(jdm._inflate("aGk=", {"_ArrayZipType_": "identity"}, {"base64": True}, 2), b"hi")

    def test_shuffle(self):
        self.assertEqual(jdm._unshuffle(b"abc", 2), b"abc")
        self.assertEqual(jdm._shuffle(b"abc", 2), b"abc")
        with self.assertRaises(ValueError):
            jdm._shuffle_width({"_ArrayShuffle_": -1})
        a = np.arange(10, dtype=np.int16)
        d = {
            "_ArrayType_": "int16",
            "_ArraySize_": [10],
            "_ArrayZipType_": "zlib",
            "_ArrayShuffle_": 2,
            "_ArrayZipData_": zlib.compress(jdm._shuffle(a.tobytes(), 2)),
        }
        np.testing.assert_array_equal(jd.decode(d), a)

    def test_unsupported_codec(self):
        with self.assertRaises(Exception):
            jd.decode(
                {
                    "_ArrayType_": "double",
                    "_ArraySize_": [1],
                    "_ArrayZipType_": "foo",
                    "_ArrayZipData_": b"x",
                }
            )
        with self.assertRaises(Exception):
            jd.encode(np.zeros(400), compression="foo")
        with self.assertRaises(Exception):
            jd.decode({"_ArrayType_": "double", "_ArraySize_": [1]})

    def test_arraydata_forms(self):
        a = np.arange(3, dtype=np.uint8)
        out = jdm._decode_dense({"_ArrayType_": "uint8", "_ArraySize_": [3], "_ArrayData_": a}, {})
        self.assertEqual(out.tolist(), [0, 1, 2])
        out = jdm._decode_dense(
            {"_ArrayType_": "double", "_ArrayData_": [1, 2, 3, 4], "_ArrayZipSize_": [2, 2]}, {}
        )
        self.assertEqual(out.shape, (2, 2))
        out = jdm._decode_dense(
            {"_ArrayType_": "double", "_ArrayData_": [1, 2, 3], "_ArrayZipSize_": [2, 2]}, {}
        )
        self.assertEqual(out.shape, (3,))
        out = jdm._decode_dense(
            {"_ArrayType_": "logical", "_ArraySize_": 1, "_ArrayData_": [1]}, {}
        )
        self.assertIs(out, True)
        out = jdm._decode_dense(
            {
                "_ArrayType_": "double",
                "_ArraySize_": [2],
                "_ArrayZipType_": "zlib",
                "_ArrayZipData_": zlib.compress(np.array([1.0, 2.0]).tobytes()),
            },
            {},
        )
        self.assertEqual(out.tolist(), [1.0, 2.0])
        out = jdm._decode_dense(
            {
                "_ArrayType_": "double",
                "_ArrayZipType_": "zlib",
                "_ArrayZipData_": zlib.compress(np.array([1.0]).tobytes()),
            },
            {},
        )
        self.assertEqual(out.tolist(), [[1.0]])

    def test_string_arraydata(self):
        class S(str):
            pass

        # a str _ArrayData_ is read as a raw buffer (np.frombuffer)
        with self.assertRaises(Exception):
            jdm._decode_dense({"_ArrayType_": "uint8", "_ArrayData_": "abc"}, {})

    def test_enum(self):
        d = {"_EnumKey_": "a", "_EnumValue_": [1, 0, 1]}
        self.assertEqual(jd.decode(d), ["a", None, "a"])
        d = {
            "_EnumKey_": {"_ArrayType_": "double", "_ArraySize_": [2], "_ArrayData_": [5, 6]},
            "_EnumValue_": {
                "_ArrayType_": "uint8",
                "_ArraySize_": [2, 2],
                "_ArrayData_": [1, 2, 2, 1],
            },
        }
        self.assertEqual(jd.decode(d), [[5.0, 6.0], [6.0, 5.0]])
        self.assertIsInstance(jd.decode(d, enum=False), dict)

    @unittest.skipUnless(HAVE_SCIPY, "scipy not installed")
    def test_sparse(self):
        import scipy.sparse as sp

        m = sp.random(30, 40, density=0.4, format="csr", random_state=1)
        enc = jd.encode(m, compressarraysize=10, base64=True)
        self.assertIn("_ArrayZipData_", enc)
        np.testing.assert_allclose(jd.decode(enc, base64=True).toarray(), m.toarray())
        enc = jd.encode(m, compression="base64", compressarraysize=10)
        np.testing.assert_allclose(jd.decode(enc).toarray(), m.toarray())
        enc = jd.encode(m, compression="zlib", compressarraysize=10, nthread=2)
        np.testing.assert_allclose(jd.decode(enc).toarray(), m.toarray())
        c = (m + 1j * m).tocsr()
        enc = jd.encode(c)
        np.testing.assert_allclose(jd.decode(enc).toarray(), c.toarray())
        # flat _ArrayData_ and a scalar _ArraySize_
        d = {
            "_ArrayType_": "double",
            "_ArraySize_": 3,
            "_ArrayIsSparse_": True,
            "_ArrayData_": [1, 2, 5.0],
        }
        with self.assertRaises(Exception):
            jd.decode(d)
        d = {
            "_ArrayType_": "double",
            "_ArraySize_": [2, 2],
            "_ArrayIsSparse_": True,
            "_ArrayIsComplex_": True,
            "_ArrayData_": [1, 2, 3, 4],
        }
        self.assertEqual(jd.decode(d).toarray()[0, 1], 3 + 4j)
        e = jd.encode(sp.csr_matrix((3, 3)))
        self.assertEqual(e["_ArraySize_"], [3, 3])

    def test_sparse_without_scipy(self):
        with mock.patch.dict(sys.modules, {"scipy": None, "scipy.sparse": None}):
            self.assertFalse(jdm._issparse(np.zeros(2)))
            with self.assertRaises(ImportError):
                jd.decode(
                    {
                        "_ArrayType_": "double",
                        "_ArraySize_": [2, 2],
                        "_ArrayIsSparse_": True,
                        "_ArrayData_": [[1], [1], [1]],
                    }
                )

    def test_encode_misc(self):
        self.assertEqual(jd.encode(np.float32(1.5)), np.float32(1.5))
        e = jd.encode(np.complex64(1 + 2j))
        self.assertEqual(e["_ArraySize_"], 1)
        self.assertEqual(jd.decode(e), 1 + 2j)
        enc = jd.encode(np.arange(400.0), compression="zlib", nthread=2)
        np.testing.assert_array_equal(jd.decode(enc), np.arange(400.0))
        enc = jd.encode(np.arange(401, dtype=np.int16), shuffle=4)
        self.assertNotIn("_ArrayShuffle_", enc)  # 802 bytes: not a multiple of 4
        np.testing.assert_array_equal(jd.decode(enc), np.arange(401))
        enc = jd.encode(np.arange(400.0), compression=None)
        self.assertIn("_ArrayData_", enc)
        d = {"_ArrayData_": np.arange(3), 1.5: "x", "k": np.nan, float("nan"): 1}
        e = jdm.encodedict(d)
        self.assertEqual(e["_NaN_"], 1)
        self.assertIs(e["_ArrayData_"], d["_ArrayData_"])
        self.assertEqual(e["k"], "_NaN_")
        self.assertEqual(jd.decode({"_NaN_": 1}), {"_NaN_": 1})
        self.assertEqual(jdm.decodedict({float("inf"): 1}), {"_Inf_": 1})
        self.assertEqual(
            jd.decode(("_Inf_", "-_Inf_", "abcd_")), [float("inf"), float("-inf"), "abcd_"]
        )
        self.assertEqual(jd.decode({1, 2}, inplace=True), [1, 2])

    def test_block_index(self):
        # payloads over one zlibmt block (4 MiB) carry _ArrayZipOffsets_
        a = np.arange(600000, dtype=np.float64)
        enc = jd.encode(a, nthread=2)
        self.assertIn("_ArrayZipOffsets_", enc)
        np.testing.assert_array_equal(jd.decode(enc, nthread=2), a)
        if HAVE_SCIPY:
            import scipy.sparse as sp

            n = 180000
            m = sp.csr_matrix((np.ones(n), (np.arange(n), np.zeros(n, dtype=int))), shape=(n, 1))
            enc = jd.encode(m, nthread=2)
            self.assertIn("_ArrayZipOffsets_", enc)
            self.assertEqual(jd.decode(enc).nnz, n)

    def test_encode_import_error_fallback(self):
        with mock.patch.object(jdm, "_compress_data", side_effect=ImportError("x")):
            with redirect_stdout(io.StringIO()):
                enc = jd.encode(np.arange(400.0), compression="zlib")
        self.assertEqual(enc["_ArrayZipType_"], "zlib")

    def test_jsonfilter(self):
        self.assertEqual(jdm.jsonfilter(np.array([1.0, np.nan, np.inf])), [1.0, "_NaN_", "_Inf_"])
        self.assertEqual(jdm.jsonfilter(np.float64(-np.inf)), "-_Inf_")
        self.assertEqual(jdm.jsonfilter(np.float64(np.nan)), "_NaN_")
        self.assertEqual(jdm.jsonfilter(float("nan")), "_NaN_")
        self.assertEqual(jdm.jsonfilter(float("inf")), "_Inf_")
        self.assertEqual(jdm.jsonfilter(float("-inf")), "-_Inf_")
        self.assertIsNone(jdm.jsonfilter(1.0))
        self.assertIsNone(jdm.jsonfilter(object()))
        self.assertEqual(jdm._specials_out([1.0, [float("-inf")]]), [1.0, ["-_Inf_"]])

    def test_datalink(self):
        with tempfile.TemporaryDirectory() as td:
            fn = os.path.join(td, "linked.json")
            with open(fn, "w") as f:
                json.dump({"a": {"b": 5}}, f)
            with mock.patch.object(jfm, "jdlink", return_value=({"a": {"b": 5}}, fn)) as jl:
                out = jd.decode({"_DataLink_": "file://" + fn + ":$.a.b"}, maxlinklevel=1)
                self.assertEqual(out, 5)
                out = jd.decode({"_DataLink_": "file://" + fn}, maxlinklevel=1)
                self.assertEqual(out, {"a": {"b": 5}})
                self.assertEqual(jl.call_count, 2)
            with mock.patch.object(jfm, "jdlink", return_value=(None, os.path.join(td, "no"))):
                self.assertIsNone(jd.decode({"_DataLink_": "http://x/y.json"}, maxlinklevel=1))
        with self.assertRaises(Exception):
            jd.decode({"_DataLink_": ""}, maxlinklevel=1)
        # links not followed without maxlinklevel
        self.assertEqual(jd.decode({"_DataLink_": "x"}), {"_DataLink_": "x"})


# ============================================================================
# jdata.jfile
# ============================================================================


class TestJFileRoots(unittest.TestCase):
    def test_json_roots(self):
        self.assertEqual(jfm._json_roots("﻿1 2"), [1, 2])
        with self.assertRaises(ValueError):
            jfm._json_roots("   ")

    def test_member_path(self):
        self.assertEqual(jfm._member_path("$", "a"), "$.a")
        self.assertEqual(jfm._member_path("$", "a.b"), "$['a.b']")
        self.assertEqual(jfm._member_path("$", ""), "$['']")

    def test_resolve_roots(self):
        mm = [["MmapVersion", "0.0.1"]]
        self.assertEqual(jfm._resolve_roots([mm]), mm)
        rec = {"_DataInfo_": {"_DataReplaces_": "$.a"}, "_DataRecord_": [1, 2]}
        doc = {"a": {"_DataReplace_": "$1"}, "b": [{"c": 1}]}
        self.assertEqual(jfm._resolve_roots([mm, doc, rec]), {"a": [1, 2], "b": [{"c": 1}]})
        self.assertEqual(jfm._resolve_roots([{"x": 1}, 5]), [{"x": 1}, 5])
        with self.assertRaises(ValueError):
            jfm._resolve_roots([{"a": {"_DataReplace_": "bad"}}, 1])
        with self.assertRaises(ValueError):
            jfm._resolve_roots([{"a": {"_DataReplace_": "$5"}}, 1])
        with self.assertRaises(ValueError):
            jfm._resolve_roots([{"z": {"_DataReplace_": "$1"}}, rec])
        stub = {"_DataInfo_": {"_DataReplaces_": "$.a"}, "_DataRecord_": {"_DataReplace_": "$1"}}
        with self.assertRaises(ValueError):
            jfm._resolve_roots([{"a": {"_DataReplace_": "$1"}}, stub])
        self.assertFalse(jfm._is_record({"_DataInfo_": 1, "_DataRecord_": 2}))
        self.assertFalse(jfm._is_record(3))

    @unittest.skipUnless(HAVE_BJDATA, "bjdata not installed")
    def test_bjdata_roots_fallbacks(self):
        import bjdata

        mm = [["MmapVersion", "0.0.1"]]
        buf = bjdata.dumpb({"a": 1})

        def old_loadb(b, **kw):
            if "allroots" in kw:
                raise TypeError("allroots")
            return old_loadb.value

        with mock.patch.object(bjdata, "loadb", old_loadb):
            old_loadb.value = {"a": 1}
            self.assertEqual(jfm._bjdata_roots(buf), [{"a": 1}])
            old_loadb.value = [mm, {"a": 1}]
            self.assertEqual(jfm._bjdata_roots(buf), [mm, {"a": 1}])
            old_loadb.value = mm
            fake_dec = types.ModuleType("bjdata.decoder")
            fake_dec.loadb = lambda b, **kw: [mm, {"b": 2}]
            with mock.patch.dict(sys.modules, {"bjdata.decoder": fake_dec}):
                self.assertEqual(jfm._bjdata_roots(buf), [mm, {"b": 2}])
            fake_dec.loadb = lambda b, **kw: (_ for _ in ()).throw(RuntimeError("x"))
            with mock.patch.dict(sys.modules, {"bjdata.decoder": fake_dec}):
                self.assertEqual(jfm._bjdata_roots(buf), [mm])


class TestJFileIO(TmpCase):
    def test_load_save_dispatch(self):
        data = {"a": np.arange(5.0), "b": "x"}
        for ext in (".json", ".jdt"):
            fn = self.path("t" + ext)
            jd.save(data, fn)
            np.testing.assert_array_equal(jd.load(fn)["a"], data["a"])
        if HAVE_BJDATA:
            fn = self.path("t.bjd")
            jd.save(data, fn)
            np.testing.assert_array_equal(jd.load(fn)["a"], data["a"])
            fn = self.path("t.ubj")
            jfm.save(data, fn)
            self.assertEqual(jfm.loadb(fn)["b"], "x")
        with self.assertRaises(Exception):
            jd.load(self.path("t.xyz"))
        with self.assertRaises(Exception):
            jd.save(data, self.path("t.xyz"))
        csvf = self.path("t.csv")
        with open(csvf, "w") as f:
            f.write("a,b\n1,2\n")
        self.assertEqual(jfm.load(csvf)["a"].tolist(), [1.0])

    def test_load_dispatch_mocked(self):
        with mock.patch.object(jfm, "loadjnifti", return_value="nii") as m1, mock.patch.object(
            jfm, "loadgifti", return_value="gii"
        ) as m2:
            self.assertEqual(jfm.load("x.nii"), "nii")
            self.assertEqual(jfm.load("x.gii"), "gii")
        with mock.patch.object(jfm, "savenifti") as s1, mock.patch.object(
            jfm, "savegifti"
        ) as s2, mock.patch.object(jfm, "saveh5") as s3, mock.patch.object(jfm, "savesnirf") as s4:
            jfm.save({}, "x.nii")
            jfm.save({}, "x.gii")
            jfm.save({}, "x.h5")
            jfm.save({}, "x.snirf")
            self.assertTrue(s1.called and s2.called and s3.called and s4.called)

    def test_text_options(self):
        fn = self.path("t.json")
        jfm.savet({"a": 1}, fn, indent=2)
        self.assertEqual(jfm.loadt(fn, decode=False), {"a": 1})
        self.assertEqual(jfm.loadts(b'{"a": 1}'), {"a": 1})
        self.assertEqual(jfm.loadts("[1,2]", decode=False), [1, 2])
        s = jfm.show({"a": np.nan}, string=True)
        self.assertIn("_NaN_", s)
        with redirect_stdout(io.StringIO()) as out:
            jfm.show([1], encode=False)
        self.assertEqual(out.getvalue().strip(), "[1]")

    def test_savejson_alias(self):
        # regression: savejson took no data argument
        fn = self.path("alias.json")
        jfm.savejson({"x": [1, 2]}, fn)
        self.assertEqual(jfm.loadjson(fn), {"x": [1, 2]})

    @unittest.skipUnless(HAVE_BJDATA, "bjdata not installed")
    def test_binary_aliases(self):
        fn = self.path("b.bjd")
        jfm.savebj({"x": np.arange(3)}, fn)
        self.assertEqual(jfm.loadbj(fn)["x"].tolist(), [0, 1, 2])
        fn = self.path("b.ubj")
        jfm.saveubjson({"y": 2}, fn)
        self.assertEqual(jfm.loadubjson(fn)["y"], 2)
        buf = jfm.dumpb({"z": 1})
        self.assertEqual(jfm.loadbs(buf), {"z": 1})
        self.assertEqual(jfm.loadbs(buf, decode=False), {"z": 1})
        self.assertEqual(jfm.loadb(fn, decode=False)["y"], 2)
        jfm.saveb({"q": 1}, fn, encode=False)
        self.assertEqual(jfm.loadb(fn), {"q": 1})

    def test_bjdata_missing(self):
        with mock.patch.dict(sys.modules, {"bjdata": None}):
            for fn, args in (
                (jfm.loadbs, (b"x",)),
                (jfm.dumpb, ({},)),
                (jfm.loadb, (self.path("x.bjd"),)),
                (jfm.saveb, ({}, self.path("x.bjd"))),
            ):
                with self.assertRaises(ImportError):
                    fn(*args)

    def test_msgpack(self):
        fake = types.ModuleType("msgpack")
        fake.packb = lambda d, **kw: json.dumps(d).encode()
        fake.unpack = lambda f, raw=False, **kw: json.loads(f.read().decode())
        fn = self.path("m.msgpack")
        with mock.patch.dict(sys.modules, {"msgpack": fake}):
            jfm.savejd({"a": 1}, fn)
            self.assertEqual(jfm.loadjd(fn), {"a": 1})
            with self.assertRaises(TypeError):
                jfm.savemsgpack({"a": object()}, fn)
            with self.assertRaises(OSError):
                jfm.savemsgpack({"a": 1}, os.path.join(self.tmp, "nodir", "m.msgpack"))
        with mock.patch.dict(sys.modules, {"msgpack": None}):
            with self.assertRaises(ValueError):
                jfm.loadmsgpack(fn)

    @unittest.skipUnless(HAVE_SCIPY, "scipy not installed")
    def test_loadmat(self):
        from scipy.io import savemat

        fn = self.path("m.mat")
        savemat(
            fn, {"elem": np.array([[1, 2, 3]], dtype=np.int32), "v": np.ones((2, 2)), "s": "txt"}
        )
        d = jfm.loadjd(fn)
        self.assertEqual(d["elem"].tolist(), [[0, 1, 2]])
        self.assertEqual(d["v"].shape, (2, 2))
        self.assertNotIn("__header__", d)

    def test_loadjd_savejd_dispatch(self):
        with self.assertRaises(ValueError):
            jfm.loadjd("")
        with self.assertRaises(ValueError):
            jfm.savejd({}, "")
        fn = self.path("v.bval")
        np.savetxt(fn, np.array([1.0, 2.0]))
        self.assertEqual(jfm.loadjd(fn).tolist(), [1.0, 2.0])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.assertIsNone(jfm.loadjd(self.path("x.unknown")))
            self.assertIsNone(jfm.savejd({}, self.path("x.unknown")))
        # suffix overrides the extension; .gz suffixes
        fn = self.path("t.txt")
        jfm.savejd({"a": 1}, fn, suffix=".json")  # regression: save() rejected .txt
        self.assertEqual(jfm.loadjd(fn, suffix=".json"), {"a": 1})
        fn = self.path("c.csv.gz")
        jfm.savejd({"a": [1, 2]}, fn)
        self.assertEqual(jfm.loadjd(fn)["a"].tolist(), [1.0, 2.0])
        if HAVE_BJDATA:
            fn = self.path("t.jdb")
            jfm.savejd({"a": 1}, fn)
            self.assertEqual(jfm.loadjd(fn), {"a": 1})
        with mock.patch.object(jfm, "saveubjson") as su, mock.patch.object(jfm, "loadbj") as lb:
            jfm.savejd({}, "x.ubj", suffix=".ubj")
            jfm.loadjd("x.ubj")
            self.assertTrue(su.called and lb.called)
        with mock.patch.object(jfm, "savenifti") as sn, mock.patch.object(
            jfm, "loadnifti"
        ) as ln, mock.patch.object(jfm, "saveh5") as sh, mock.patch.object(
            jfm, "loadh5"
        ) as lh, mock.patch.object(
            jfm, "savesnirf"
        ) as ss, mock.patch.object(
            jfm, "loadsnirf"
        ) as ls, mock.patch.object(
            jfm.np, "savetxt"
        ) as st:
            jfm.savejd({}, "x.nii.gz")
            jfm.loadjd("x.nii.gz")
            jfm.savejd({}, "x.h5")
            jfm.loadjd("x.h5")
            jfm.savejd({}, "x.snirf")
            jfm.loadjd("x.snirf")
            jfm.savejd({}, "x.bvec")
            for m in (sn, ln, sh, lh, ss, ls, st):
                self.assertTrue(m.called)

    def test_loadrawfile(self):
        fn = self.path("r.txt")
        with open(fn, "w") as f:
            f.write("hello")
        self.assertEqual(jfm.loadrawfile(fn), "hello")
        with open(fn, "wb") as f:
            f.write(b"\xff\xfe\x00")
        self.assertEqual(jfm.loadrawfile(fn), b"\xff\xfe\x00")
        real_open = open

        def flaky(name, mode="r", *a, **k):
            if "b" in mode:
                raise IOError("denied")
            return real_open(name, mode, *a, **k)

        with mock.patch("builtins.open", flaky):
            with self.assertRaises(ValueError):
                jfm.loadrawfile(fn)

    def test_forceindex(self):
        r = jfm._forceindex({"data": {"x": 1}, "probe": 2}, "data")
        self.assertEqual(list(r.keys()), ["probe", "data1"])
        r = jfm._forceindex({"data": [1, 2]}, "data")
        self.assertEqual(r, {"data": [1, 2]})


class TestJFileNetwork(TmpCase):
    """URL loads, the download cache and jdlink, with urlopen mocked"""

    def setUp(self):
        TmpCase.setUp(self)
        self.cache = self.path("cache")
        os.makedirs(self.cache)
        self._cwd = os.getcwd()
        os.chdir(self.tmp)
        self._p = [
            mock.patch.dict(os.environ, {"HOME": self.path("home")}),
            mock.patch.dict(jfm.__dict__, {"NEUROJSON_CACHE": self.cache}),
        ]
        for p in self._p:
            p.start()

    def tearDown(self):
        for p in self._p:
            p.stop()
        os.chdir(self._cwd)
        TmpCase.tearDown(self)

    def urlopen(self, payload):
        self.calls = []

        def fake(url, *a, **k):
            self.calls.append(url)
            if isinstance(payload, Exception):
                raise payload
            return _FakeResponse(payload)

        return mock.patch.object(jfm.urllib.request, "urlopen", fake)

    def test_jsoncache(self):
        # a local file
        fn = self.path("local.json")
        with open(fn, "w") as f:
            f.write("{}")
        self.assertEqual(jfm.jsoncache(fn), (fn, True))
        self.assertEqual(jfm.jsoncache("file://" + fn), (fn, True))
        # neurojson.io paths, with and without a file
        cp, fname = jfm.jsoncache("https://neurojson.io:7777/db1/doc1")
        self.assertEqual(fname, "doc1.json")
        self.assertEqual(cp[0], self.cache)
        cp, fname = jfm.jsoncache("https://neurojson.io/db1/doc1/file.nii")
        self.assertEqual(fname, "file.nii")
        cp, fname = jfm.jsoncache("https://neurojson.org/io/stat.cgi?db=abc&doc=def&file=x.json")
        self.assertEqual(fname, "x.json")
        cp, fname = jfm.jsoncache("https://example.com/path/data.jnii#frag")
        self.assertTrue(fname.endswith(".jnii"))
        cp, fname = jfm.jsoncache("https://example.com/nosuffix")
        self.assertEqual(len(fname), 64)
        # without NEUROJSON_CACHE: the domain/db/doc folders
        with mock.patch.dict(jfm.__dict__):
            del jfm.__dict__["NEUROJSON_CACHE"]
            cp, fname = jfm.jsoncache("https://neurojson.io/db1/doc1")
            self.assertTrue(
                all(c.endswith(os.path.join("neurojson.io", "db1", "doc1")) for c in cp)
            )
            cp, fname = jfm.jsoncache(self.path("nofile.json"))
            self.assertEqual(fname, self.path("nofile.json"))
            # a cached copy is found
            os.makedirs(os.path.join(self.tmp, ".neurojson", "io", "db9", "doc9"))
            hit = os.path.join(self.tmp, ".neurojson", "io", "db9", "doc9", "f.json")
            with open(hit, "w") as f:
                f.write("{}")
            cp, found = jfm.jsoncache(
                "https://neurojson.org/io/stat.cgi?db=db9&doc=doc9&file=f.json"
            )
            self.assertIs(found, True)
            self.assertEqual(os.path.realpath(cp), os.path.realpath(hit))
        cp, fname = jfm.jsoncache(("a", "b"))
        self.assertIsNone(fname)
        for plat in ("darwin", "win32"):
            with mock.patch.object(jfm, "platform", plat), mock.patch.dict(
                os.environ, {"PROGRAMDATA": self.tmp}
            ):
                cp, fname = jfm.jsoncache("https://example.com/a.json")
                self.assertEqual(cp[0], self.cache)

    def test_home_is_cwd(self):
        with mock.patch.dict(os.environ, {"HOME": os.getcwd()}):
            cp, fname = jfm.jsoncache("https://example.com/a.json")
            self.assertEqual(cp[0], self.cache)

    def test_cache_folder_created(self):
        with mock.patch.dict(jfm.__dict__, {"NEUROJSON_CACHE": self.path("newcache")}):
            with self.urlopen(b"[1]"), redirect_stdout(io.StringIO()):
                data, fname, cp = jfm.downloadlink("https://example.com/n.json")
        self.assertEqual(data, [1])
        self.assertTrue(os.path.isdir(self.path("newcache")))

    def test_downloadlink_and_load(self):
        payload = json.dumps({"a": [1, 2]}).encode()
        with self.urlopen(payload), redirect_stdout(io.StringIO()):
            data, fname, cp = jfm.downloadlink("https://example.com/x/data.json")
            self.assertEqual(data, {"a": [1, 2]})
            self.assertTrue(os.path.isfile(fname))
            # now served from the cache, no download
            self.calls[:] = []
            data, fname2, cp = jfm.downloadlink("https://example.com/x/data.json")
            self.assertEqual(data, {"a": [1, 2]})
            self.assertEqual(self.calls, [])
            # load() and loadjd() with URLs
            self.assertEqual(jfm.load("https://example.com/x/data.json"), {"a": [1, 2]})
            self.assertEqual(
                jfm.loadjd("https://example.com/x/data.json", downloadonly=False), {"a": [1, 2]}
            )
            # downloadonly: the cached file is loaded by loadjd's extension dispatch
            self.assertEqual(jfm.loadjd("https://example.com/x/data.json"), {"a": [1, 2]})
            # nocache: parse the bytes in memory
            data, fname, cp = jfm.downloadlink("https://example.com/y", nocache=True)
            self.assertEqual(data, {"a": [1, 2]})
            self.assertEqual(jfm.loadurl("https://example.com/y"), {"a": [1, 2]})
            # a download that is not JData is returned as None
            data, fname, cp = jfm.downloadlink("https://example.com/z/file.bin", showlink=0)
            self.assertIsNone(data)
            with self.assertRaises(Exception):
                jfm.loadurl("ftp://example.com/y")
            # a URL load() cannot parse: falls back to the extension of the cached name
            with self.assertRaises(Exception):
                jfm.load("https://example.com/z/file2.bin")

    @unittest.skipUnless(HAVE_BJDATA, "bjdata not installed")
    def test_nocache_binary_and_garbage(self):
        with self.urlopen(jfm.dumpb({"b": 1})):
            data, _, _ = jfm.downloadlink("https://example.com/b", nocache=True)
            self.assertEqual(data, {"b": 1})
        with self.urlopen(b"\xff\x00garbage"):
            data, _, _ = jfm.downloadlink("https://example.com/c", nocache=True)
            self.assertEqual(data, b"\xff\x00garbage")

    def test_url_errors(self):
        import urllib.error

        with self.urlopen(urllib.error.URLError("offline")), redirect_stdout(io.StringIO()):
            with self.assertRaises(urllib.error.URLError):
                jfm.downloadlink("https://example.com/e.json")
            with self.assertRaises(urllib.error.URLError):
                jfm.loadurl("https://example.com/e.json")

    def test_jdlink(self):
        payload = json.dumps([1, 2, 3]).encode()
        urls = [
            "https://example.com/a1.json&size=10",
            "https://example.com/a2.json",
            "https://example.com/skip.txt",
        ]
        with self.urlopen(payload), redirect_stdout(io.StringIO()) as out:
            data, fnames = jfm.jdlink(urls, regex=r"\.json")
            self.assertEqual(data, [[1, 2, 3], [1, 2, 3]])
            self.assertEqual(len(fnames), 2)
            self.assertIn("total 2 links, 10 buf, 1 files with unknown size", out.getvalue())
            data, fname = jfm.jdlink([urls[0]])
            self.assertEqual(data, [1, 2, 3])
            data, fname = jfm.jdlink(urls[1], opt={"showlink": 0})
            self.assertEqual(data, [1, 2, 3])


# ============================================================================
# jdata.h5
# ============================================================================


@unittest.skipUnless(HAVE_H5PY, "h5py not installed")
class TestH5(TmpCase):
    def test_roundtrip_types(self):
        from jdata.h5 import saveh5, loadh5

        fn = self.path("a.h5")
        a = OrderedDict(
            [
                ("m", np.arange(6.0).reshape(2, 3)),
                ("s", "hello"),
                ("b", True),
                ("c", 2 + 3j),
                ("z", np.array([[1 + 2j, 3j], [1, 2]])),
                ("c64", np.array([1 + 1j], dtype=np.complex64)),
                ("i32", np.int32(7)),
                ("f", 3.5),
                ("by", b"bytes"),
                ("lst", ["x", None, [1, 2]]),
                ("one", [5]),
                ("empty", []),
                ("obj", object()),
                ("sub", {"k": 1}),
                ("cmp", np.zeros(2, dtype=[("x", "i4"), ("y", "f4")])),
                ("strs", np.array(["ab", "cd"], dtype="S2")),
            ]
        )
        saveh5(a, fn)
        r, meta = loadh5(fn)
        d = r["data"]
        np.testing.assert_array_equal(d["m"], a["m"])
        self.assertEqual(d["s"], "hello")
        self.assertEqual(d["c"], 2 + 3j)  # regression: complex read back
        np.testing.assert_array_equal(d["z"], a["z"])
        self.assertEqual(d["c64"].dtype, np.complex64)
        self.assertEqual(d["i32"], 7)  # regression: numpy scalars were dropped
        self.assertEqual(d["by"], "bytes")
        self.assertEqual(d["lst1"], "x")
        self.assertEqual(d["lst31"], 1)
        self.assertEqual(d["one"], 5)
        self.assertNotIn("empty", d)
        self.assertNotIn("obj", d)
        self.assertEqual(d["sub"]["k"], 1)
        self.assertEqual(d["cmp"].dtype.names, ("x", "y"))  # other compounds kept as read
        self.assertEqual(d["strs"].tolist(), ["ab", "cd"])
        self.assertIn("m", meta["data"])

    def test_options(self):
        from jdata.h5 import saveh5, loadh5

        fn = self.path("o.h5")
        m = np.arange(6.0).reshape(2, 3)
        z = m + 1j * m
        # transpose round trip (regression: loadh5 ignored its transpose keyword)
        saveh5({"m": m, "z": z}, fn, transpose=1)
        with h5py.File(fn, "r") as h:
            self.assertEqual(h["data/m"].shape, (3, 2))
        d = loadh5(fn, transpose=1)[0]["data"]
        np.testing.assert_array_equal(d["m"], m)
        np.testing.assert_array_equal(d["z"], z)
        # rootname='' writes to the root group (regression), a positional root path
        saveh5({"a": 1}, fn, rootname="")
        self.assertEqual(list(loadh5(fn)[0].keys()), ["a"])
        saveh5({"a": 1}, fn, "/grp")
        self.assertIn("grp", loadh5(fn)[0])
        saveh5({"a": 1}, fn, "rootname", "named")
        self.assertIn("named", loadh5(fn)[0])
        # compression
        saveh5(
            {"big": np.arange(200.0), "small": np.arange(3.0)},
            fn,
            compression="gzip",
            compressarraysize=10,
        )
        with h5py.File(fn, "r") as h:
            self.assertEqual(h["data/big"].compression, "gzip")
            self.assertIsNone(h["data/small"].compression)
        np.testing.assert_array_equal(loadh5(fn)[0]["data"]["big"], np.arange(200.0))
        # append: a new root in an existing file, and replacing a dataset
        saveh5({"a": 1}, fn, rootname="r1")
        saveh5({"b": 2}, fn, rootname="r2", append=1)
        saveh5({"b": 3}, fn, rootname="r2", append=1)
        r = loadh5(fn)[0]
        self.assertEqual(r["r1"]["a"], 1)
        self.assertEqual(r["r2"]["b"], 3)
        # jdata encoding before saving, and decoding after loading
        saveh5({"x": np.arange(4.0)}, fn, jdata=1)
        r = loadh5(fn, jdata=1)[0]
        np.testing.assert_array_equal(r["data"]["x"], np.arange(4.0))
        # variable-length string option
        saveh5({"s": "abc"}, fn, variablelengthstring=1)
        self.assertEqual(loadh5(fn)[0]["data"]["s"], "abc")
        # errors
        with self.assertRaises(ValueError):
            saveh5({}, fn)
        with self.assertRaises(ValueError):
            saveh5({"a": 1}, "")

    def test_save_errors(self):
        from jdata.h5 import saveh5

        fn = self.path("e.h5")
        with h5py.File(fn, "w") as h:
            h.create_dataset("data", data=1)
            with self.assertRaises(ValueError):
                saveh5(5, h)  # a dataset "data" already exists
            saveh5(6, h, append=1)
            self.assertEqual(h["data"][()], 6)
        # a failure while writing closes the file it opened
        with mock.patch("h5py.Group.create_dataset", side_effect=RuntimeError("disk full")):
            with self.assertRaises(RuntimeError):
                saveh5({"a": 1}, fn)
            with self.assertRaises(RuntimeError):
                saveh5({"a": 1}, fn, append=1)
        with h5py.File(fn, "r"):
            pass  # not left open

    def test_load_paths_and_handles(self):
        from jdata.h5 import saveh5, loadh5

        fn = self.path("p.h5")
        saveh5({"g": {"x": np.arange(3), "y": "s"}, "v": 1.5}, fn)
        r, m = loadh5(fn, "/data/g")
        self.assertEqual(sorted(r.keys()), ["x", "y"])
        r, m = loadh5(fn, "/data/v")  # regression: an existing dataset path failed
        self.assertEqual(r["v"], 1.5)
        with self.assertRaises(ValueError):
            loadh5(fn, "/v")  # a dataset in the root group that is not there
        with self.assertRaises(ValueError):
            loadh5(fn, "/nope/v")
        r, m = loadh5(fn, "/data/g", "order", "alphabet")
        self.assertEqual(list(r.keys()), ["x", "y"])
        r, m = loadh5(fn, "order", "alphabet")
        r, m = loadh5(fn, order="alphabet", regroup=1)
        with h5py.File(fn, "r") as h:
            r, m = loadh5(h)
            self.assertIn("data", r)
        with self.assertRaises(ValueError):
            loadh5(self.path("missing.h5"))
        # an attribute, stringarray and a custom complexformat
        with h5py.File(fn, "w") as h:
            ds = h.create_dataset("v", data=np.arange(3))
            ds.attrs["unit"] = "mm"
            dt = np.dtype([("re", "f8"), ("im", "f8")])
            c = np.zeros(2, dtype=dt)
            c["re"], c["im"] = [1, 2], [3, 4]
            h.create_dataset("c", data=c)
            dt2 = np.dtype([("A", "f8"), ("B", "f8")])
            h.create_dataset("c2", data=np.ones(2, dtype=dt2))
            h.create_dataset("u", data=np.array("unicode", dtype=h5py.string_dtype()))
        r, m = loadh5(fn, complexformat=["A", "B"])
        self.assertEqual(m["v"]["unit"], "mm")
        self.assertEqual(r["c"].tolist(), [1 + 3j, 2 + 4j])
        self.assertEqual(r["c2"].tolist(), [1 + 1j, 1 + 1j])
        self.assertEqual(r["u"], "unicode")

    @unittest.skipUnless(HAVE_SCIPY, "scipy not installed")
    def test_sparse_save(self):
        # regression: sparse matrices were silently skipped by saveh5
        import scipy.sparse as sp
        from jdata.h5 import saveh5, loadh5

        fn = self.path("sp.h5")
        m = sp.random(4, 5, density=0.4, format="csr", random_state=2)
        c = (m + 1j * m).tocsc()
        saveh5({"m": m, "c": c, "e": sp.csr_matrix((3, 3))}, fn)
        d = loadh5(fn)[0]["data"]
        np.testing.assert_allclose(d["m"], m.toarray())
        np.testing.assert_allclose(d["c"], c.toarray())
        self.assertEqual(d["e"].shape, (3, 3))
        saveh5({"m": m}, fn, compression="gzip", compressarraysize=2)
        with h5py.File(fn, "r") as h:
            self.assertEqual(h["data/m"].compression, "gzip")
        np.testing.assert_allclose(loadh5(fn)[0]["data"]["m"], m.toarray())

    def test_vlen_bytes(self):
        # regression: bytes with variablelengthstring were written as an empty dataset
        from jdata.h5 import saveh5, loadh5

        fn = self.path("v.h5")
        saveh5({"b": b"text"}, fn, variablelengthstring=1)
        self.assertEqual(loadh5(fn)[0]["data"]["b"], "text")

    def test_append_retry(self):
        from jdata.h5 import saveh5

        fn = self.path("r.h5")
        real = h5py.Group.create_dataset
        state = {"n": 0}

        def flaky(self, name, *a, **k):
            state["n"] += 1
            ds = real(self, name, *a, **k)
            if state["n"] == 1:
                raise RuntimeError("partial write")
            return ds

        with mock.patch("h5py.Group.create_dataset", flaky):
            saveh5({"a": 1}, fn, append=1)
        with h5py.File(fn, "r") as h:
            self.assertEqual(h["data/a"][()], 1)
        self.assertEqual(state["n"], 2)

    def test_read_failures(self):
        from jdata.h5 import saveh5, loadh5

        fn = self.path("f.h5")
        saveh5({"g": {"x": 1}}, fn)
        real_keys = h5py.Group.keys

        def keys(self):
            if self.name != "/":
                raise RuntimeError("bad group")
            return real_keys(self)

        with mock.patch("h5py.Group.keys", keys):
            with self.assertRaises(RuntimeError):
                loadh5(fn)
        with mock.patch("h5py.Dataset.__getitem__", side_effect=RuntimeError("bad read")):
            with self.assertRaises(RuntimeError):
                loadh5(fn)
        with mock.patch.object(
            h5py.Dataset, "attrs", new_callable=mock.PropertyMock, side_effect=RuntimeError
        ):
            d, meta = loadh5(fn)
        self.assertEqual(d["data"]["g"]["x"], 1)
        self.assertEqual(meta["data"]["g"]["x"], {})

    def test_sparse_compound(self):
        from jdata.h5 import loadh5

        fn = self.path("s.h5")
        dt = np.dtype([("SparseIndex", "u8"), ("Real", "f8"), ("Imag", "f8")])
        sp = np.zeros(2, dtype=dt)
        sp["SparseIndex"], sp["Real"], sp["Imag"] = [1, 4], [5, 6], [1, 0]
        dt2 = np.dtype([("SparseIndex", "u8"), ("Real", "f8")])
        sp2 = np.zeros(2, dtype=dt2)
        sp2["SparseIndex"], sp2["Real"] = [2, 3], [7, 8]
        with h5py.File(fn, "w") as h:
            h.create_dataset("sc", data=sp).attrs["SparseArraySize"] = [2, 2]
            h.create_dataset("sr", data=sp2).attrs["SparseArraySize"] = [2, 2]
            h.create_dataset("nosize", data=sp2)
        r = loadh5(fn)[0]
        self.assertEqual(r["sc"].tolist(), [[5 + 1j, 0], [0, 6]])
        self.assertEqual(r["sr"].tolist(), [[0, 8], [7, 0]])
        self.assertEqual(r["nosize"].dtype.names, ("SparseIndex", "Real"))

    def test_load_errors(self):
        from jdata.h5 import loadh5

        fn = self.path("x.h5")
        with h5py.File(fn, "w") as h:
            h.create_dataset("v", data=1)
        with mock.patch("h5py.Group.keys", side_effect=RuntimeError("bad")):
            with self.assertRaises(RuntimeError):
                loadh5(fn)

    def test_regroup(self):
        from jdata.h5 import regrouph5

        self.assertEqual(regrouph5(None), {})
        r = regrouph5({"a1": np.ones(2), "a2": np.zeros(2), "b": {"c1": 1, "c2": 2}, "x0": 1})
        self.assertEqual(r["a"].shape, (2, 2))
        self.assertEqual(r["b"]["c"].tolist(), [1, 2])
        r = regrouph5({"a1": 1, "a3": {"q": 1}, "z": 0})
        self.assertIn("a1", r)
        self.assertIn("a3", r)
        # regression: indexed fields outside the filter were dropped
        r = regrouph5({"a1": 1, "a2": 2, "n1": 3, "m1": {"q": 1}}, ["a"])
        self.assertEqual(r["a"].tolist(), [1, 2])
        self.assertEqual(r["n1"], 3)
        self.assertEqual(r["m1"], {"q": 1})
        r = regrouph5({"data1": 1, "aux1": 2, "other1": 5}, "snirf")
        self.assertEqual(r["data"].tolist(), [1])
        r = regrouph5({"a1": np.ones(2), "a2": np.ones(3), "a3": {"k1": 1}})
        self.assertEqual(len(r["a"]), 3)
        self.assertEqual(r["a"][2], {"k": 1})
        r = regrouph5({"a1": np.ones(2), "a2": np.ones(3)})
        self.assertIsInstance(r["a"], list)
        r = regrouph5({"a1": np.ones(2), "a2": 1})
        self.assertEqual(len(r["a"]), 2)
        self.assertEqual(regrouph5(5), {})

    def test_reorder_and_aos(self):
        from jdata.h5 import _reorder_dict_fields, aos2soa, soa2aos, _move_field_to_first

        d = OrderedDict([("a", 1), ("b", 2), ("c", 3)])
        _reorder_dict_fields([d], 0, 2)
        self.assertEqual(list(d.keys()), ["c", "a", "b"])
        _reorder_dict_fields([d], 0, 9)
        with self.assertRaises(ValueError):
            aos2soa(5)
        self.assertEqual(aos2soa({"a": 1}), {"a": 1})
        self.assertEqual(aos2soa([{"a": 1}]), {"a": 1})
        self.assertEqual(aos2soa([]), {})
        st = aos2soa(
            [{"a": 1, "v": np.array([1, 2]), "o": [1]}, {"a": 2, "v": np.array([3]), "o": [1, 2]}]
        )
        self.assertEqual(st["a"].tolist(), [1, 2])
        self.assertEqual(st["v"].tolist(), [1, 2, 3])
        # (a ragged column: a list, or an object array on numpy < 1.24)
        self.assertEqual([list(x) for x in st["o"]], [[1], [1, 2]])
        with self.assertRaises(ValueError):
            soa2aos([1])
        self.assertEqual(soa2aos({"a": [1, 2], "b": [3]}), [])
        self.assertEqual(soa2aos({"a": 1, "b": "x"}), [{"a": 1, "b": "x"}])
        self.assertEqual(soa2aos({"a": [], "b": []}), [])
        self.assertEqual(soa2aos({}), [])
        self.assertEqual(soa2aos({"a": [1, 2], "b": [3, 4]}), [{"a": 1, "b": 3}, {"a": 2, "b": 4}])
        self.assertEqual(_move_field_to_first(5, "x"), 5)
        self.assertEqual(list(_move_field_to_first({"a": 1, "x": 2}, "x").keys()), ["x", "a"])

    def test_snirf_create_decode(self):
        from jdata.h5 import jsnirfcreate, snirfcreate, snirfdecode

        j = jsnirfcreate(comment="c")
        self.assertEqual(list(j["SNIRFData"].keys())[0], "formatVersion")
        self.assertEqual(j["SNIRFData"]["comment"], "c")
        s = jsnirfcreate(Format="snirf")
        self.assertIn("nirs", s)
        self.assertIn("nirs", snirfcreate())
        self.assertIn("SNIRFData", snirfcreate("jsnirf"))
        self.assertEqual(snirfdecode(None), {})
        raw = {
            "formatVersion": "1.0",
            "nirs": {
                "data1": {
                    "measurementList1": {"sourceIndex": 1},
                    "measurementList2": {"sourceIndex": 2},
                }
            },
        }
        r = snirfdecode(raw, "jsnirf")
        self.assertEqual(list(r.keys()), ["SNIRFData"])
        self.assertEqual(list(r["SNIRFData"].keys())[0], "formatVersion")
        raw = {"formatVersion": "1.0", "nirs1": {"a": 1}, "nirs2": {"a": 2}}
        r = snirfdecode(raw, "jsnirf")
        self.assertEqual([x["formatVersion"] for x in r["SNIRFData"]], ["1.0", "1.0"])
        raw = {"formatVersion": "1.0", "nirs": {"data": {"measurementList": [{"s": 1}, {"s": 2}]}}}
        r = snirfdecode(raw, "jsnirf")
        self.assertEqual(r["SNIRFData"]["data"]["measurementList"]["s"].tolist(), [1, 2])
        self.assertIn("nirs", snirfdecode({"formatVersion": "1.0", "nirs": {}}))


@unittest.skipUnless(HAVE_H5PY, "h5py not installed")
class TestSnirfFiles(TmpCase):
    def _snirf(self):
        from jdata.h5 import snirfcreate

        ml = {
            "sourceIndex": [1, 1],
            "detectorIndex": [1, 2],
            "wavelengthIndex": [1, 1],
            "dataType": [1, 1],
            "dataTypeIndex": [1, 1],
        }
        return snirfcreate(
            data={
                "dataTimeSeries": np.random.rand(5, 2),
                "time": np.arange(5.0),
                "measurementList": ml,
            }
        )

    def test_savesnirf_loadsnirf(self):
        # regression: savesnirf to .snirf recursed through save() forever
        fn = self.path("t.snirf")
        jfm.savesnirf(self._snirf(), fn)
        r = jfm.loadsnirf(fn)
        self.assertEqual(list(r.keys()), ["formatVersion", "nirs"])
        ml = r["nirs"]["data"][0]["measurementList"]
        self.assertEqual([m["detectorIndex"] for m in ml], [1, 2])
        r = jfm.loadjsnirf(
            fn, format="jsnirf"
        )  # regression: format reached snirfdecode as a keyword
        self.assertIn("SNIRFData", r)
        r = jfm.loadsnirf(fn, fmt="snirf")  # one option: snirfdecode's format
        self.assertIn("nirs", r)
        with self.assertRaises(ValueError):
            jfm.loadsnirf("")
        # list measurementList and stim
        s = self._snirf()
        s["nirs"]["data"]["measurementList"] = [{"sourceIndex": [1], "detectorIndex": 1}]
        s["nirs"]["stim"] = [{"name": "a"}, {"name": "b"}]
        jfm.savesnirf(s, fn)
        r = jfm.loadsnirf(fn)
        self.assertEqual(len(r["nirs"]["stim"]), 2)
        s = self._snirf()
        s["nirs"]["data"]["measurementList"] = {"sourceIndex": 1, "detectorIndex": 2}
        jfm.savesnirf(s, fn)
        with h5py.File(fn, "r") as h:
            self.assertEqual(h["nirs/data1/measurementList/detectorIndex"].dtype, np.int32)

    def test_savesnirf_other_formats(self):
        s = self._snirf()
        j = {"SNIRFData": dict(s["nirs"], formatVersion="1.0")}
        fn = self.path("t.h5")
        jfm.savesnirf(j, fn)
        self.assertIn("nirs", h5py.File(fn, "r"))
        jfm.savesnirf({"SNIRFData": {"a": 1}}, self.path("t.jnirs"))
        self.assertIn("SNIRFData", jfm.loadjd(self.path("t.jnirs")))
        if HAVE_BJDATA:
            jfm.savesnirf({"a": 1}, self.path("t.bnirs"))
            self.assertIn("SNIRFData", jfm.loadjsnirf(self.path("t.bnirs")))
        jfm.savesnirf({"a": 1}, self.path("t.mat"))  # .mat output is not written
        self.assertFalse(os.path.exists(self.path("t.mat")))
        with self.assertRaises(ValueError):
            jfm.savesnirf({"a": 1}, self.path("t.xyz"))
        with self.assertRaises(ValueError):
            jfm.savesnirf({}, self.path("t.snirf"))

    def test_loadsnirf_outfile(self):
        fn = self.path("t.snirf")
        jfm.savesnirf(self._snirf(), fn)
        with mock.patch.object(jfm, "save") as sv:
            jfm.loadsnirf(fn, filename=self.path("o.jnirs"), format="snirf")
            jfm.loadsnirf(fn, filename=self.path("o.bnirs"), format="snirf")
            jfm.loadsnirf(fn, filename=self.path("o.mat"), format="snirf")
            self.assertEqual(sv.call_count, 2)
        with self.assertRaises(ValueError):
            jfm.loadsnirf(fn, filename=self.path("o.xyz"), format="snirf")

    def test_jsnirf_files(self):
        with self.assertRaises(ValueError):
            jfm.loadjsnirf("")
        with self.assertRaises(ValueError):
            jfm.loadjsnirf("x.txt")
        fn = self.path("t.jnirs")
        jfm.savejsnirf({"SNIRFData": {"a": 1}}, fn)
        self.assertEqual(jfm.loadjsnirf(fn)["SNIRFData"]["a"], 1)
        if HAVE_BJDATA:
            fn = self.path("t.bnirs")
            jfm.savejsnirf({"SNIRFData": {"a": 1}}, fn)
            self.assertEqual(jfm.loadjsnirf(fn)["SNIRFData"]["a"], 1)
        fn = self.path("t.snirf")
        jfm.savejsnirf(self._snirf(), fn)
        self.assertIn("nirs", jfm.loadjsnirf(fn))
        with self.assertRaises(ValueError):
            jfm.savejsnirf({}, fn)
        with self.assertRaises(ValueError):
            jfm.savejsnirf({"a": 1}, self.path("x.txt"))


# ============================================================================
# jdata.csvtsv
# ============================================================================


class TestCsvTsv(TmpCase):
    def test_load_variants(self):
        fn = self.path("t.dat")
        with open(fn, "w") as f:
            f.write("a,b\n1,x\n2,y\n")
        self.assertEqual(csvm.load_csv_tsv(fn)["b"], ["x", "y"])
        # regression: cells were split into characters by group_column
        rows = csvm.load_csv_tsv(fn, return_dict=False)
        self.assertEqual(rows, [["a", "b"], [1, "x"], [2, "y"]])
        self.assertEqual(csvm.load_csv_tsv(fn, header=False)["col_0"], ["a", 1, 2])
        raw = csvm.load_csv_tsv(fn, return_dict=False, convert_numeric=False)
        self.assertEqual(raw[1], ["1", "x"])
        self.assertEqual(csvm.loadcsv(fn)["a"].tolist(), [1.0, 2.0])
        tsv = self.path("t.tsv")
        with open(tsv, "w") as f:
            f.write("a\tb\n1\t2\n")
        self.assertEqual(csvm.loadtsv(tsv)["b"].tolist(), [2.0])
        gz = self.path("t.tsv.gz")
        with gzip.open(gz, "wt") as f:
            f.write("a\tb\n1\t\xb5V\n")
        self.assertEqual(csvm.load_csv_tsv(gz)["b"], ["\xb5V"])
        lat = self.path("l.csv")
        with open(lat, "wb") as f:
            f.write(b"u\n\xb5V\n")
        self.assertEqual(csvm.load_csv_tsv(lat)["u"], ["\xb5V"])
        empty = self.path("e.csv")
        open(empty, "w").close()
        self.assertEqual(csvm.load_csv_tsv(empty), {})
        self.assertEqual(csvm.load_csv_tsv(empty, return_dict=False), [])
        self.assertEqual(csvm.load_csv_tsv(empty, header=False), [])

    def test_load_close_error(self):
        lat = self.path("l.csv")
        with open(lat, "wb") as f:
            f.write(b"u\n\xb5V\n")
        real_open = open
        handles = []

        def tracking_open(*a, **k):
            h = real_open(*a, **k)
            handles.append(h)
            return h

        class BadClose(object):
            def __init__(self, h):
                self.h = h

            def read(self):
                return self.h.read()

            def close(self):
                self.h.close()
                raise IOError("close failed")

        calls = []

        def opener(name, mode="r", encoding=None, errors=None):
            h = real_open(name, mode, encoding=encoding, errors=errors)
            calls.append(h)
            return BadClose(h) if len(calls) == 1 else h

        with mock.patch("builtins.open", opener):
            self.assertEqual(csvm.load_csv_tsv(lat)["u"], ["\xb5V"])

    def test_tonumbers_group(self):
        self.assertEqual(csvm.tonumbers(5), 5)
        self.assertEqual(csvm.tonumbers("  "), "  ")
        self.assertTrue(np.isnan(csvm.tonumbers("n/a")))
        self.assertEqual(csvm.tonumbers("1e3"), 1000.0)
        self.assertEqual(csvm.tonumbers("0x1"), "0x1")
        self.assertEqual(csvm.tonumbers("abc"), "abc")
        out = csvm.group_column(["1", "2", "3", "4", "x"])
        self.assertIsInstance(out, list)
        out = csvm.group_column(["1", "2", "3", "4", "5", "6", "x"])
        self.assertTrue(np.isnan(out[-1]))
        out = csvm.group_column([1, 2, 3, 4, 5, 6, None])
        self.assertTrue(np.isnan(out[-1]))
        out = csvm.group_column(["1", "2", "3", "4", "5", "1e2"])
        self.assertEqual(out[-1], 100.0)

    def test_save_variants(self):
        fn = self.path("o.tsv")
        csvm.save_csv_tsv({"a": [1, 2], "b": ["x"]}, fn)
        with open(fn) as f:
            self.assertEqual(f.read().splitlines(), ["a\tb", "1\tx", "2\t"])
        fn = self.path("o.csv")
        csvm.save_csv_tsv([["a", "b"], [1, 2]], fn, compress=True)
        with gzip.open(fn + ".gz", "rt") as f:
            self.assertEqual(f.read().splitlines(), ["a,b", "1,2"])
        csvm.save_csv_tsv({}, self.path("empty.csv"))

    def test_enum(self):
        self.assertEqual(csvm.encode_enum_column([]), [])
        self.assertEqual(csvm.encode_enum_column(["a", "b"]), ["a", "b"])
        e = csvm.encode_enum_column(["a", "b"] * 10, compress=False)
        self.assertIn("_ArrayData_", e["_EnumValue_"])
        self.assertEqual(csvm.decode_enum_column(e), ["a", "b"] * 10)
        vals = list(range(300)) * 3
        e = csvm.encode_enum_column(vals)
        self.assertEqual(e["_EnumValue_"]["_ArrayType_"], "uint16")
        self.assertEqual(csvm.decode_enum_column(e), vals)
        self.assertEqual(csvm.decode_enum_column([1]), [1])
        self.assertEqual(csvm.decode_enum_column({"a": 1}), {"a": 1})
        with self.assertRaises(ValueError):
            csvm.decode_enum_column(
                {"_EnumKey_": [1], "_EnumValue_": {"_ArrayZipData_": "", "_ArrayZipType_": "lz4"}}
            )
        with self.assertRaises(ValueError):
            csvm.decode_enum_column({"_EnumKey_": [1], "_EnumValue_": {}})

    def test_enum_uint32(self):
        vals = list(range(70000)) * 3
        e = csvm.encode_enum_column(vals)
        self.assertEqual(e["_EnumValue_"]["_ArrayType_"], "uint32")

    def test_tsv2json_json2tsv(self):
        fn = self.path("p.tsv")
        with open(fn, "w") as f:
            f.write(
                "participant_id\tage\tgroup\n"
                + "".join("s%d\t%d\tctl\n" % (i, 20 + i % 2) for i in range(9))
            )
        self.assertIn("group", csvm.tsv2json(fn))
        r = csvm.tsv2json(fn, compress=True, skip_columns=["participant_id"], is_participants=True)
        self.assertTrue(csvm.is_enum_encoded(r["group"]))
        self.assertIsInstance(r["participant_id"], list)
        self.assertEqual(csvm.tsv2json([]), {})
        r = csvm.tsv2json([["a", "b"], [1], [2, 3]])
        self.assertEqual(r, {"a": [1, 2], "b": ["", 3]})
        self.assertEqual(csvm.json2tsv({}), "")
        self.assertIsNone(csvm.json2tsv({}, self.path("x.tsv")))
        enc = csvm.encode_enum_column(["a"] * 5)
        s = csvm.json2tsv(
            OrderedDict(
                [
                    ("e", enc),
                    ("n", [None, np.int64(3), float("nan"), 1.5]),
                    ("one", 7),
                    ("arr", np.array([1, 2])),
                ]
            )
        )
        lines = s.splitlines()
        self.assertEqual(lines[0], "e\tn\tone\tarr")
        self.assertEqual(lines[1], "a\t\t7\t[1 2]")
        self.assertEqual(lines[2], "a\t3\t\t")
        self.assertEqual(lines[3], "a\tn/a\t\t")
        out = self.path("o.tsv")
        self.assertIsNone(csvm.json2tsv({"a": [1]}, out))
        with open(out) as f:
            self.assertEqual(f.read(), "a\n1\n")

    def test_save_with_enum(self):
        fn = self.path("o.json")
        csvm.save_csv_tsv_with_enum(
            [["participant_id", "sex", "g"]] + [["s%d" % i, "M", "a"] for i in range(6)] + [["s9"]],
            fn,
            compress_enum=True,
            skip_columns=["participant_id"],
            is_participants=True,
        )
        with open(fn) as f:
            d = json.load(f)
        self.assertIn("_EnumKey_", d["g"])
        self.assertEqual(d["sex"][-1], "")
        csvm.save_csv_tsv_with_enum([], self.path("e.json"), compress_enum=True)
        fn = self.path("o.tsv")
        csvm.save_csv_tsv_with_enum({"a": [1]}, fn)
        with open(fn) as f:
            self.assertEqual(f.read().splitlines(), ["a", "1"])


if __name__ == "__main__":
    unittest.main()

"""Conformance with the JData, BJData and JSON-Mmap specifications, and interoperability with
jsonlab (zmat) and jdai: codecs, the logical type, special values, shuffle, endianness, chunks,
enumerations, fill values, and files of several roots (JSON-Mmap tables, _DataReplace_)"""

import base64
import json
import os
import struct
import tempfile
import unittest
import zlib

import numpy as np

import jdata as jd
from jdata.jdata import encode, decode


def zipd(raw):
    return np.frombuffer(zlib.compress(raw), np.uint8)


class TestCodecs(unittest.TestCase):
    def test_lz4_is_a_raw_block(self):
        try:
            import lz4.block
            import lz4.frame
        except ImportError:
            self.skipTest("lz4 not installed")
        a = np.linspace(0, 1, 500)
        e = encode(a, compression="lz4", compressarraysize=0)
        z = bytes(e["_ArrayZipData_"])
        self.assertNotEqual(z[:4], b"\x04\x22\x4d\x18")  # no frame
        self.assertEqual(lz4.block.decompress(z, uncompressed_size=a.nbytes), a.tobytes())
        self.assertTrue(np.array_equal(decode(e), a))
        # LZ4 frames written by older releases still read
        e["_ArrayZipData_"] = lz4.frame.compress(a.tobytes())
        self.assertTrue(np.array_equal(decode(e), a))

    def test_zstd(self):
        try:
            import zstandard  # noqa: F401
        except ImportError:
            self.skipTest("zstandard not installed")
        a = np.arange(1000, dtype=np.int32)
        self.assertTrue(np.array_equal(decode(encode(a, compression="zstd", compressarraysize=0)), a))

    def test_lzma_with_a_known_size(self):
        # an .lzma stream that records its size and has no end marker (as jdai writes it)
        z = base64.b64decode(
            "XQAQAACgAAAAAAAAAAAAaH6/CoKtHOZcgYz22Ud7zPmNXX8xbzR4xqKxHkcodUbZLjGoBUNdWVVO8wriEM7hT76HEGwGqUO9/hGu"
        )
        d = {"_ArrayType_": "int32", "_ArraySize_": [40], "_ArrayZipType_": "lzma",
             "_ArrayZipSize_": [1, 40], "_ArrayZipData_": np.frombuffer(z, np.uint8)}
        self.assertTrue(np.array_equal(decode(d), np.arange(40, dtype=np.int32)))
        a = np.arange(100.0)
        self.assertTrue(np.array_equal(decode(encode(a, compression="lzma", compressarraysize=0)), a))

    def test_no_compression(self):
        a = np.arange(1000.0)
        self.assertNotIn("_ArrayZipData_", encode(a, compression=None))
        self.assertNotIn("_ArrayZipData_", encode(a, compression=""))


class TestAnnotations(unittest.TestCase):
    def test_logical(self):
        b = np.array([True, False, True] * 200)
        for kw in ({}, {"compression": "zlib", "compressarraysize": 0}):
            e = encode(b, **kw)
            self.assertEqual(e["_ArrayType_"], "logical")
            self.assertEqual(decode(e).dtype, np.bool_)
            self.assertTrue(np.array_equal(decode(e), b))

    def test_special_values_in_array_data(self):
        d = {"_ArrayType_": "double", "_ArraySize_": [4], "_ArrayData_": ["_NaN_", "_Inf_", "-_Inf_", 1.0]}
        v = decode(d)
        self.assertTrue(np.isnan(v[0]) and v[1] == np.inf and v[2] == -np.inf and v[3] == 1)

    def test_json_has_no_bare_nan(self):
        with tempfile.TemporaryDirectory() as t:
            p = os.path.join(t, "n.json")
            jd.save({"v": np.array([np.nan, np.inf, -np.inf, 1.0])}, p, compression="")
            text = open(p).read()
            json.loads(text, parse_constant=lambda c: self.fail("bare %s in the JSON" % c))
            v = jd.load(p)["v"]
            self.assertTrue(np.isnan(v[0]) and v[1] == np.inf and v[2] == -np.inf)

    def test_flags_in_one_element_lists(self):
        d = {"_ArrayType_": "double", "_ArraySize_": [1], "_ArrayIsComplex_": [True], "_ArrayData_": [[1], [2]]}
        self.assertTrue(np.array_equal(decode(d), np.array([1 + 2j])))

    def test_shuffle(self):
        a = np.arange(1000, dtype=np.int32).reshape(10, 100)
        e = encode(a, compression="zlib", compressarraysize=0, shuffle=True)
        self.assertEqual(e["_ArrayShuffle_"], 4)
        self.assertTrue(np.array_equal(decode(e), a))

    def test_big_endian_payload(self):
        x = np.arange(12, dtype=np.int32).reshape(3, 4)
        d = {"_ArrayType_": "int32", "_ArraySize_": [3, 4], "_ArrayZipEndian_": "big", "_ArrayZipType_": "zlib",
             "_ArrayZipSize_": [1, 12], "_ArrayZipData_": zipd(x.astype(">i4").tobytes())}
        self.assertTrue(np.array_equal(decode(d), x))

    def test_fill_value(self):
        d = {"_ArrayType_": "double", "_ArraySize_": [3], "_ArrayFillValue_": -1, "_ArrayData_": [1, -1, 2]}
        v = decode(d)
        self.assertTrue(np.isnan(v[1]) and v[0] == 1 and v[2] == 2)


class TestChunks(unittest.TestCase):
    x = np.arange(12, dtype=np.int32).reshape(3, 4)

    def base(self, **k):
        d = {"_ArrayType_": "int32", "_ArraySize_": [3, 4], "_ArrayZipType_": "zlib", "_ArrayZipSize_": [1, 12]}
        d.update(k)
        return d

    def test_flat_chunks(self):
        f = self.x.ravel()
        d = self.base(_ArrayChunks_=[5], _ArrayZipData_=[zipd(f[:5].tobytes()), zipd(f[5:10].tobytes()), zipd(f[10:].tobytes())])
        self.assertTrue(np.array_equal(decode(d), self.x))

    def test_dense_nd_tiles(self):
        tiles = [zipd(np.ascontiguousarray(self.x[i:i + 2, j:j + 3]).tobytes()) for i in (0, 2) for j in (0, 3)]
        self.assertTrue(np.array_equal(decode(self.base(_ArrayChunks_=[2, 3], _ArrayZipData_=tiles)), self.x))

    def test_special_chunks(self):
        # a number: that value everywhere; null: _ArrayFillValue_ (else 0)
        tiles = [zipd(np.ascontiguousarray(self.x[0:2, 0:3]).tobytes()), 7, None,
                 zipd(np.ascontiguousarray(self.x[2:3, 3:4]).tobytes())]
        want = self.x.copy()
        want[0:2, 3:4] = 7
        want[2:3, 0:3] = 0
        self.assertTrue(np.array_equal(decode(self.base(_ArrayChunks_=[2, 3], _ArrayZipData_=tiles)), want))


class TestEnumerations(unittest.TestCase):
    def test_codes(self):
        self.assertEqual(decode({"c": {"_EnumKey_": ["a", "b"], "_EnumValue_": [1, 2, 0, 1]}})["c"], ["a", "b", None, "a"])

    def test_compressed_codes(self):
        codes = {"_ArrayType_": "uint8", "_ArraySize_": [4], "_ArrayZipType_": "zlib", "_ArrayZipSize_": [1, 4],
                 "_ArrayZipData_": zipd(bytes([1, 2, 2, 1]))}
        self.assertEqual(decode({"_EnumKey_": ["a", "b"], "_EnumValue_": codes}), ["a", "b", "b", "a"])


class TestRoots(unittest.TestCase):
    def roundtrip(self, text):
        with tempfile.TemporaryDirectory() as t:
            p = os.path.join(t, "r.jmat")
            open(p, "w").write(text)
            return jd.load(p)

    def test_mmap_table_and_replacement_records(self):
        table = '[["MmapVersion","0.5"]]\n'
        doc = '{"a":{"_DataReplace_":"$1"},"b":"keep","c":[1,{"_DataReplace_":"$2"}]}\n'
        rec1 = '{"_DataInfo_":{"_DataReplaces_":"$.a"},"_DataRecord_":[4,5,6]}\n'
        rec2 = '{"_DataInfo_":{"_DataReplaces_":"$.c[1]"},"_DataRecord_":"moved"}\n'
        v = self.roundtrip(table + doc + rec1 + rec2)
        self.assertEqual(list(v["a"]), [4, 5, 6])
        self.assertEqual(v["b"], "keep")
        self.assertEqual(v["c"][1], "moved")

    def test_mismatched_record_is_an_error(self):
        text = '[["MmapVersion","0.5"]]{"a":{"_DataReplace_":"$1"}}{"_DataInfo_":{"_DataReplaces_":"$.z"},"_DataRecord_":1}'
        with self.assertRaises(ValueError):
            self.roundtrip(text)

    def test_bjdata_table_is_dropped(self):
        try:
            import bjdata  # noqa: F401
        except ImportError:
            self.skipTest("bjdata not installed")
        table = b"[[SU\x0bMmapVersionSU\x030.5]]"
        doc = b"{U\x01aU\x07}"
        with tempfile.TemporaryDirectory() as t:
            p = os.path.join(t, "r.pmat")
            open(p, "wb").write(table + doc)
            self.assertEqual(jd.load(p), {"a": 7})

    def test_bjdata_table_is_dropped_by_the_pure_python_decoder(self):
        # older bjdata releases, when their C extension cannot load, return such roots as a list
        try:
            import bjdata
            import bjdata.decoder
        except ImportError:
            self.skipTest("bjdata not installed")
        from unittest import mock

        with mock.patch.object(bjdata, "loadb", bjdata.decoder.loadb):
            self.assertEqual(jd.loadbs(b"[[SU\x0bMmapVersionSU\x030.5]]{U\x01aU\x07}"), {"a": 7})


if __name__ == "__main__":
    unittest.main()

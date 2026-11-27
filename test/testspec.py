"""Conformance with the JData, BJData and JSON-Mmap specifications, and interoperability with
jsonlab (zmat) and jdi: codecs, the logical type, special values, shuffle, endianness, chunks,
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
    def test_zstd(self):
        try:
            import zstandard  # noqa: F401
        except ImportError:
            self.skipTest("zstandard not installed")
        a = np.arange(1000, dtype=np.int32)
        self.assertTrue(np.array_equal(decode(encode(a, compression="zstd", compressarraysize=0)), a))

    def test_lzma_with_a_known_size(self):
        # an .lzma stream that records its size and has no end marker (as jdi writes it)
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


if __name__ == "__main__":
    unittest.main()

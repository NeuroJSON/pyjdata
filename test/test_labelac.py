"""labelac: the codec (vectorized numpy) and JData's _ArrayZipType_ "labelac\""""
import unittest

import numpy as np

import jdata as jd
from jdata import labelac


class TestLabelac(unittest.TestCase):
    def seg(self):
        z, y, x = np.mgrid[0:24, 0:32, 0:40]
        return ((x - 20) ** 2 + (y - 16) ** 2 + (z - 12) ** 2 < 100).astype(np.uint8) + (x > 30).astype(np.uint8) * 2

    def test_known_stream(self):
        # MATLAB's magic(6) > 18, in its memory order (the bytes jdai and zmat write)
        m = np.array([[35, 1, 6, 26, 19, 24], [3, 32, 7, 21, 23, 25], [31, 9, 2, 22, 27, 20], [8, 28, 33, 17, 10, 15],
                      [30, 5, 34, 12, 14, 16], [4, 36, 29, 13, 18, 11]])
        a = (m > 18).astype(np.uint8).T
        self.assertEqual(list(labelac.compress(a)), [1, 1, 6, 6, 36, 2, 0, 1, 1, 200, 255, 211, 93, 57, 173, 181, 220])
        self.assertEqual(labelac.decode(labelac.compress(a)), a.tobytes())

    def test_round_trips(self):
        s = self.seg()
        for a in (s, s.astype(np.int32) * 100000 - 7, s.astype(np.uint64) << 40, np.zeros((3, 4), np.uint8), s[0, 0]):
            z = labelac.compress(a)
            self.assertTrue(np.array_equal(labelac.decompress(z, a.dtype, a.shape), a))
        self.assertEqual(labelac.decode(labelac.encode(b"", 1, 1, 1)), b"")
        with self.assertRaises(ValueError):
            labelac.decode(b"\x02\x01")

    def test_jdata(self):
        s = self.seg()
        for opt in ({}, {"chunks": [8, 16, 16]}):
            enc = jd.encode({"seg": s, "mask": s > 0}, compression="labelac", compressarraysize=0, **opt)
            self.assertEqual(enc["seg"]["_ArrayZipType_"], "labelac")
            back = jd.decode(enc)
            self.assertTrue(np.array_equal(back["seg"], s) and np.array_equal(back["mask"], s > 0))


if __name__ == "__main__":
    unittest.main()

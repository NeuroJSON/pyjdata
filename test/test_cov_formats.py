"""Coverage tests for the data-format modules: jeeg, jgifti, jnifti, njbids, njcouch, njcas,
jctf, jmef3 and jfiff

Run:
    python -m unittest -v test.test_cov_formats

No network: urlopen is mocked wherever a module talks HTTP.
"""

import gzip
import hashlib
import io
import json
import os
import struct
import sys
import tempfile
import unittest
import warnings
from contextlib import redirect_stdout
from unittest import mock

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

import jdata.jeeg as jeeg
import jdata.jgifti as jg
import jdata.jnifti as jn
from testjeeg import write_edf, write_brainvision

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
        self._td = tempfile.TemporaryDirectory(prefix="pyjdata_cov_formats_")
        self.tmp = self._td.name

    def tearDown(self):
        self._td.cleanup()

    def path(self, *names):
        return os.path.join(self.tmp, *names)

    def write(self, name, data, mode="w"):
        fn = self.path(name)
        os.makedirs(os.path.dirname(fn), exist_ok=True)
        with open(fn, mode) as f:
            f.write(data)
        return fn


# ============================================================================
# jeeg
# ============================================================================


def _edf_plus(path, reserved="EDF+D", nrec=2, persig=40, tals=None):
    """An EDF+ file: one data signal, then an "EDF Annotations" signal holding TALs"""
    if tals is None:
        tals = [
            b"+0\x14\x14\x00+0.5\x150.25\x14stim\x14\x00+bad\x14x\x14\x00+1\x15zz\x14\x14\x00",
            b"+2\x14\x14\x00+2.5\x14resp\x14\x00",
        ]
    sig = np.zeros((2, nrec * persig), dtype=np.int64)
    sig[0] = np.arange(nrec * persig)
    for r in range(nrec):
        blob = tals[r].ljust(persig * 2, b"\x00")[: persig * 2]
        sig[1, r * persig : (r + 1) * persig] = np.frombuffer(blob, "<i2")
    write_edf(path, nsig=2, nrec=nrec, persig=persig, signals=sig)
    with open(path, "r+b") as f:
        f.seek(192)
        f.write(("%-44s" % reserved).encode())
        f.seek(256 + 16)
        f.write(b"EDF Annotations ")


class TestJeeg(TmpCase):
    def test_edf_plus_annotations(self):
        fn = self.path("a.edf")
        _edf_plus(fn)
        out = jeeg.edf2jeeg(fn)
        ev = out["EEGEvents"]
        self.assertEqual(ev[0], {"Onset": 0.5, "Annotation": "stim", "Duration": 0.25})
        self.assertEqual(ev[-1]["Annotation"], "resp")
        self.assertEqual(out["EEGHeader"]["RecordStartTimes"], [0.0, 2.0])
        self.assertEqual(out["EEGHeader"]["NumberOfAnnotationSignals"], 1)
        rebuilt = self.path("b.edf")
        self.assertEqual(jeeg.jeeg2edf(out, rebuilt), out["EEGSource"]["SHA256"])
        info = jeeg.eeginfo(fn)
        self.assertEqual(info["Continuity"], "discontinuous")
        self.assertIsNone(jeeg._parse_tal(b"\x14x"))
        self.assertIsNone(jeeg._parse_tal(b"+abc\x14x"))
        self.assertEqual(jeeg._parse_tal(b"+1\x15q\x14t"), (1.0, None, ["t"]))
        self.assertIsNone(jeeg._parse_tal(mock.Mock(decode=mock.Mock(side_effect=RuntimeError))))

    def test_edf_variants(self):
        fn = self.path("r.edf")
        sig = np.arange(2 * 3 * 4).reshape(2, 12)
        write_edf(fn, nsig=2, nrec=3, persig=4, signals=sig)
        with open(fn, "r+b") as f:  # ragged: second signal claims 2 samples per record
            f.seek(256 + 216 * 2 + 8)
            f.write(b"2       ")
        out = jeeg.edf2jeeg(fn)
        self.assertIsInstance(out["EEGData"], list)
        fn = self.path("m.edf")
        write_edf(fn, nrec=5)
        self.assertEqual(jeeg.edf2jeeg(fn, maxsamples=8)["EEGHeader"]["NumberOfDataRecords"], 1)
        with open(fn, "r+b") as f:
            f.seek(252)
            f.write(b"0   ")
        with self.assertRaises(ValueError):
            jeeg.edf2jeeg(fn)
        fn = self.path("t.edf")
        write_edf(fn, nrec=3)
        with open(fn, "rb") as f:
            blob = f.read()
        with open(fn, "wb") as f:
            f.write(blob[:-3])  # truncated last record
        self.assertEqual(jeeg.edf2jeeg(fn)["EEGHeader"]["NumberOfDataRecords"], 2)
        self.assertEqual(jeeg._decode_fixed_width(np.zeros(7, np.uint8), 3).size, 2)
        with mock.patch.object(
            jeeg,
            "edfheader",
            return_value={
                "EDFHeader": {
                    "NumberOfSignals": 1,
                    "SamplesPerRecord": [4],
                    "NumberOfDataRecords": 1,
                    "Format": "EDF",
                    "HeaderBytes": 512,
                    "Labels": ["a"],
                }
            },
        ), mock.patch.object(jeeg.np, "fromfile", return_value=np.zeros(0, np.uint8)):
            out = jeeg.edf2jeeg(self.path("m.edf"))
        self.assertEqual(out["EEGHeader"]["NumberOfDataRecords"], 0)

    def test_eeginfo(self):
        fn = self.path("x.vhdr")
        write_brainvision(fn)
        self.assertEqual(jeeg.eeginfo(fn)["Format"], "BrainVision")
        self.assertEqual(jeeg.eeginfo(self.path("x.txt")), {})
        self.assertEqual(jeeg._scalar_from({"a": {"b": [3]}}, "b"), 3)
        self.assertIsNone(jeeg._scalar_from({"a": 1}, "b"))
        with self.assertRaises(ValueError):
            jeeg.eeg2jeeg(fn.replace(".vhdr", ".foo"))
        self.assertEqual(jeeg.eeg2jeeg(fn)["EEGHeader"]["Format"], "BrainVision")

    def test_brainvision(self):
        fn = self.path("bv.vhdr")
        write_brainvision(fn, orientation="VECTORIZED")
        self.write(
            "bv.vmrk",
            "Brain Vision Data Exchange Marker File, Version 1.0\n[Marker Infos]\nMk1=New Segment,,1,1,0\n",
        )
        j = jeeg.bv2jeeg(fn, maxsamples=30)
        self.assertEqual(j["EEGData"].shape, (3, 10))
        self.assertIn("EEGSourceMarker", j)
        out = self.path("re", "bv.vhdr")
        os.makedirs(self.path("re"))
        written = jeeg.jeeg2bv(jeeg.bv2jeeg(fn), out)
        self.assertIn("bv.vmrk", written)
        bad = dict(j, EEGHeader=dict(j["EEGHeader"], BinaryFormat="weird"))
        with self.assertRaises(ValueError):
            jeeg.jeeg2bv(bad, out)
        for text, msg in (
            ("NumberOfChannels=0\n", "no channels"),
            ("NumberOfChannels=1\nDataFormat=ASCII\n", "BINARY"),
            ("NumberOfChannels=1\n[Binary Infos]\nBinaryFormat=WEIRD\n", "unsupported"),
        ):
            hdr = self.write("e.vhdr", "Brain Vision\n[Common Infos]\n" + text)
            with self.assertRaises(ValueError) as cm:
                jeeg.bv2jeeg(hdr)
            self.assertIn(msg, str(cm.exception))
        hdr = self.write(
            "f.vhdr", "Brain Vision\n[Common Infos]\nNumberOfChannels=1\nDataFile=nothere.eeg\n"
        )
        with self.assertRaises(ValueError):
            jeeg.bv2jeeg(hdr)

    def _set(self, name, eeg):
        from scipy.io import savemat

        fn = self.path(name)
        savemat(fn, {"EEG": eeg})
        return fn

    @unittest.skipUnless(HAVE_SCIPY, "scipy not installed")
    def test_eeglab_mat(self):
        chanlocs = np.zeros((1, 2), dtype=[("labels", object)])
        chanlocs[0, 0]["labels"] = "Fz"
        chanlocs[0, 1]["labels"] = "Cz"
        fn = self._set(
            "in.set",
            {
                "nbchan": 2,
                "pnts": 5,
                "trials": 1,
                "srate": 100.0,
                "setname": "s",
                "data": np.arange(10.0).reshape(2, 5),
                "chanlocs": chanlocs,
            },
        )
        j = jeeg.eeglab2jeeg(fn)
        self.assertEqual(j["EEGData"].shape, (2, 5))
        self.assertEqual([c["Label"] for c in j["EEGChannels"]], ["Fz", "Cz"])
        self.assertEqual(jeeg.eeginfo(fn)["Format"], "EEGLAB")  # whosmat gives no values
        self.assertEqual(jeeg.eeg2jeeg(fn)["EEGHeader"]["Format"], "EEGLAB")
        written = jeeg.jeeg2eeglab(j, self.path("out.set"))
        self.assertEqual(list(written), ["out.set"])
        # epoched data, flattened
        fn = self._set(
            "ep.set",
            {"nbchan": 2, "pnts": 3, "trials": 2, "srate": 10.0, "data": np.ones((2, 3, 2))},
        )
        self.assertEqual(jeeg.eeglab2jeeg(fn)["EEGData"].shape, (2, 6))
        # external .fdt, found by the .set's own stem
        data = np.arange(8, dtype="<f4").reshape(4, 2)  # samples x channels
        with open(self.path("ext.fdt"), "wb") as f:
            f.write(data.tobytes())
        fn = self._set(
            "ext.set", {"nbchan": 2, "pnts": 4, "trials": 1, "srate": 2.0, "data": "renamed.fdt"}
        )
        j = jeeg.eeglab2jeeg(fn, maxsamples=8)
        self.assertEqual(j["EEGData"].tolist(), data.T.tolist())
        self.assertIn("EEGSourceBinary", j)
        written = jeeg.jeeg2eeglab(j, self.path("o2.set"))
        self.assertIn("ext.fdt", written)
        fn = self._set("noch.set", {"nbchan": 0, "data": "ext.fdt"})
        with open(self.path("noch.fdt"), "wb") as f:
            f.write(data.tobytes())
        with self.assertRaises(ValueError):
            jeeg.eeglab2jeeg(fn)
        with self.assertRaises(ValueError):
            jeeg.jeeg2eeglab({"EEGHeader": {}}, self.path("x.set"))
        from scipy.io import savemat

        savemat(self.path("plain.set"), {"EEG": 5})
        with self.assertRaises(ValueError):
            jeeg.eeglab2jeeg(self.path("plain.set"))

    @unittest.skipUnless(HAVE_H5PY, "h5py not installed")
    def test_eeglab_hdf5(self):
        fn = self.path("v73.set")
        name = np.array([[ord(c)] for c in "v73.fdt"] + [[0]], dtype=np.uint16)
        with h5py.File(fn, "w") as h:
            g = h.create_group("EEG")
            g.create_dataset("nbchan", data=2.0)
            g.create_dataset("pnts", data=3.0)
            g.create_dataset("srate", data=10.0)
            g.create_dataset("data", data=name)
        with open(self.path("v73.fdt"), "wb") as f:
            f.write(np.arange(6, dtype="<f4").tobytes())
        j = jeeg.eeglab2jeeg(fn)
        self.assertEqual(j["EEGData"].shape, (2, 3))
        with mock.patch("jdata.h5.loadh5", return_value={"EEG": 5}):
            with self.assertRaises(ValueError):
                jeeg.eeglab2jeeg(fn)

    def test_helpers(self):
        self.assertEqual(jeeg._chars(np.array([[72], [105], [0]])), "Hi")
        self.assertEqual(jeeg._chars([object()]), "")
        self.assertEqual(jeeg._eeglab_labels(None, 2), [])
        self.assertEqual(
            jeeg._eeglab_labels(np.array([{"labels": "A"}, 5], dtype=object), 2), ["A", ""]
        )
        self.assertEqual(jeeg._scalar(None, 7), 7)
        self.assertEqual(jeeg._scalar([], 7), 7)
        self.assertEqual(jeeg._scalar("x", 7, int), 7)

        class Odd(object):
            def __array__(self, *a, **k):
                raise RuntimeError("no array")

        o = Odd()
        self.assertIs(jeeg._scalar(o), o)
        self.assertEqual(jeeg._text(None), "")
        self.assertEqual(jeeg._text([]), "")
        self.assertEqual(jeeg._text(["ab"]), "ab")
        self.assertEqual(jeeg._text(o), str(o))
        with self.assertRaises(ValueError):
            jeeg._eeglab_fdt(self.path("a.set"), "none.fdt")


# ============================================================================
# jgifti
# ============================================================================

_GII = """<?xml version="1.0" encoding="UTF-8"?>
<GIFTI Version="1.0" NumberOfDataArrays="5">
 <MetaData><MD><Name>Subject</Name><Value>s1</Value></MD><MD><Name></Name></MD><MD><Name>NoVal</Name></MD></MetaData>
 <LabelTable><Label Key="1" Red="1" Green="0" Blue="0" Alpha="1">Red</Label><Label>nokey</Label></LabelTable>
 <DataArray Intent="NIFTI_INTENT_POINTSET" DataType="NIFTI_TYPE_FLOAT32" ArrayIndexingOrder="ColumnMajorOrder"
   Dimensionality="2" Dim0="3" Dim1="3" Encoding="ASCII" Endian="BigEndian">
  <CoordinateSystemTransformMatrix><DataSpace>NIFTI_XFORM_TALAIRACH</DataSpace>
   <TransformedSpace>NIFTI_XFORM_TALAIRACH</TransformedSpace><MatrixData>1 0 0 0 0 1 0 0 0 0 1 0 0 0 0 1</MatrixData>
  </CoordinateSystemTransformMatrix>
  <CoordinateSystemTransformMatrix><DataSpace>CUSTOM</DataSpace><MatrixData>1 2</MatrixData></CoordinateSystemTransformMatrix>
  <Data>0 1 0 0 0 1 0 0 0</Data>
 </DataArray>
 <DataArray Intent="NIFTI_INTENT_TRIANGLE" DataType="NIFTI_TYPE_INT32" Dimensionality="2" Dim0="1" Dim1="3"
   Encoding="Base64Binary"><MetaData><MD><Name>TopologicalType</Name><Value>Closed</Value></MD></MetaData>
  <Data>{tri}</Data></DataArray>
 <DataArray Intent="NIFTI_INTENT_SHAPE" DataType="NIFTI_TYPE_FLOAT32" Dim0="3" Encoding="GZipBase64Binary">
  <MetaData><MD><Name>Name</Name><Value>Thickness</Value></MD></MetaData><Data>{thick}</Data></DataArray>
 <DataArray Intent="NIFTI_INTENT_LABEL" DataType="NIFTI_TYPE_INT32" Dim0="3" Encoding="ASCII"><Data>1 1 0</Data></DataArray>
 <DataArray Intent="NIFTI_INTENT_NONE" DataType="NIFTI_TYPE_FLOAT32" Dim0="3" Encoding="ExternalFileBinary"
   ExternalFileName="ext.dat"><Data></Data></DataArray>
</GIFTI>
"""


def _gii_text():
    import base64
    import zlib

    tri = base64.b64encode(np.array([0, 1, 2], dtype="<i4").tobytes()).decode()
    thick = base64.b64encode(zlib.compress(np.array([1, 2, 3], dtype="<f4").tobytes())).decode()
    return _GII.replace("{tri}", tri).replace("{thick}", thick)


class TestJgifti(TmpCase):
    def test_parse_and_write(self):
        fn = self.write("a.gii", _gii_text())
        j = jg.gii2jgii(fn)
        self.assertEqual(j["GIFTIHeader"]["MetaData"], {"Subject": "s1", "NoVal": ""})
        self.assertEqual(list(j["GIFTIHeader"]["LabelTable"].keys()), ["1"])
        mv = j["GIFTIData"]["MeshVertex3"]
        self.assertEqual(len(mv["_DataInfo_"]["CoordSystem"]), 2)
        self.assertEqual(mv["Properties"]["Thickness"].tolist(), [1, 2, 3])
        self.assertIn("_DataLink_", mv["Properties"]["Data"])
        self.assertEqual(j["GIFTIData"]["MeshTri3"]["Data"].tolist(), [[1, 2, 3]])
        gz = self.path("a.gii.gz")
        with gzip.open(gz, "wb") as f:
            f.write(_gii_text().encode())
        self.assertEqual(jg.loadgifti(gz)["GIFTIHeader"]["Version"], "1.0")
        bad = self.write(
            "bad.gii", _gii_text().replace('Encoding="ASCII" Endian', 'Encoding="Weird" Endian')
        )
        with self.assertRaises(ValueError):
            jg.gii2jgii(bad)
        # write: properties of every kind, label table, multi coord systems, all encodings
        del j["GIFTIData"]["MeshVertex3"]["Properties"]["Data"]  # an external file: not fetched
        j["GIFTIData"]["MeshVertex3"]["Properties"]["color"] = np.ones((3, 4), np.float32)
        j["GIFTIData"]["MeshVertex3"]["Properties"]["label"] = np.array([1.0, 2.0, 0.0])
        for enc in ("ASCII", "Base64Binary", "GZipBase64Binary"):
            out = self.path("o_%s.gii.gz" % enc)
            jg.jgii2gii(j, out, encoding=enc)
            back = jg.gii2jgii(out)
            self.assertEqual(back["GIFTIData"]["MeshTri3"]["Data"].tolist(), [[1, 2, 3]])
        self.assertEqual(jg.giicodemap("nothing", 5), 5)
        self.assertEqual(jg.giicodemap("xform", "talairach"), jg.giicodemap("xform", "talairach"))
        self.assertEqual(jg.giicodemap("xform", "zzz"), "zzz")
        self.assertEqual(jg._parse_coord_system(None), {})
        self.assertEqual(jg._decode_properties({}), {})

    def test_accessors_and_links(self):
        node = np.zeros((3, 3), np.float32)
        face = np.array([[0, 1, 2]])
        j = jg.jgifticreate(node, face, {"Thick": np.arange(3.0)})
        self.assertEqual(jg.get_face(j).tolist(), [[0, 1, 2]])
        self.assertEqual(jg.get_face(j, zero_based=False).tolist(), [[1, 2, 3]])
        self.assertEqual(jg.get_property(j, "thick").tolist(), [0, 1, 2])
        self.assertIsNone(jg.get_property(j, "none"))
        self.assertIn("Thick", jg.get_properties(j))
        self.assertEqual(jg.get_metadata(j, "node"), {})
        self.assertIsNone(jg.get_metadata(j, "other"))
        self.assertIsNotNone(jg.get_coord_system(j))
        self.assertIsNone(jg.get_node({}))
        self.assertIsNone(jg.get_face({}))
        self.assertIsNone(jg.get_property({}, "x"))
        self.assertIsNone(jg.get_properties({}))
        self.assertIsNone(jg.get_coord_system({}))
        empty = {"GIFTIData": {"MeshTri3": {}}}
        self.assertIsNone(jg.get_node(empty))
        self.assertIsNone(jg.get_face(empty))
        self.assertIsNone(jg.get_property(empty, "x"))
        self.assertIsNone(jg.get_properties(empty))
        self.assertIsNone(jg.get_metadata(empty, "node"))
        self.assertIsNone(jg.get_coord_system(empty))
        self.assertIsNone(jg._get_mesh_container({"GIFTIData": {"x": 1}}))
        multi = {
            "GIFTIData": {
                "L": {"MeshVertex3": {"Data": node}, "MeshTri3": {"Data": face + 1}},
                "R": {
                    "MeshVertex3": {"Data": node},
                    "MeshTri3": {"Data": {"_DataLink_": "$.GIFTIData.L.MeshTri3.Data"}},
                },
            }
        }
        self.assertEqual(jg.get_face(multi, anatomy="R").tolist(), [[0, 1, 2]])
        bad = {"GIFTIData": {"MeshTri3": {"Data": {"_DataLink_": "http://x/y.json"}}}}
        with mock.patch.object(jg, "jdatadecode", return_value={"unresolved": 1}):
            self.assertEqual(jg.get_face(bad), {"unresolved": 1})
        self.assertEqual(
            jg._decode_jdata(
                {"_ArrayType_": "double", "_ArraySize_": [2], "_ArrayData_": [1, 2]}
            ).tolist(),
            [1.0, 2.0],
        )
        self.assertEqual(jg._decode_jdata({"plain": 1}), {"plain": 1})
        self.assertIsNone(jg._decode_jdata(None))
        self.assertEqual(jg._decode_jdata([1, 2]).tolist(), [1, 2])
        xml = jg.jgii2gii(multi)  # first surface found under an anatomy key
        self.assertIn(b"NIFTI_INTENT_TRIANGLE", xml)
        linked = {
            "GIFTIData": {
                "MeshVertex3": {
                    "Data": {"_DataLink_": "http://x"},
                    "Properties": {"p": {"_DataLink_": "http://x"}},
                },
                "MeshTri3": {"Data": {"_DataLink_": "http://x"}},
            }
        }
        with mock.patch.object(jg, "jdatadecode", return_value={"_DataLink_": "http://x"}):
            xml = jg.jgii2gii(linked)
        self.assertNotIn(b"<DataArray", xml)

    def test_files(self):
        node = np.zeros((3, 3), np.float32)
        j = jg.jgifticreate(node, np.array([[0, 1, 2]]))
        with self.assertRaises(ValueError):
            jg.savejgifti(j, self.path("x.txt"))
        with self.assertRaises(ValueError):
            jg.loadjgifti(self.path("x.txt"))
        jg.savejgifti(j, self.path("x.gii"))
        self.assertEqual(
            jg.loadjgifti(self.path("x.gii"))["GIFTIData"]["MeshTri3"]["Data"].tolist(), [[1, 2, 3]]
        )
        jg.savegifti(j, self.path("y.gii"))
        jg.savejgifti(j, self.path("x.jgii"))
        self.assertIn("GIFTIData", jg.loadjgifti(self.path("x.jgii")))

    def test_class(self):
        node = np.zeros((3, 3), np.float32)
        face = np.array([[0, 1, 2]])
        g = jg.JGifti(node=node, face=face, anatomy="L")
        self.assertEqual(g.surfaces, ["L"])
        self.assertTrue(g.is_multi_surface)
        self.assertEqual(g.anatomy, "L")
        g.anatomy = "L"
        self.assertEqual(g.nnode(), 3)
        self.assertEqual(g.nface(), 1)
        g["Thick"] = [1, 2, 3]
        self.assertIn("Thick", g)
        self.assertEqual(g["Thick"].tolist(), [1, 2, 3])
        self.assertEqual(g.property_names(), ["Thick"])
        self.assertIn("Thick", g.properties())
        g.labels = {"1": {"Label": "a", "RGBA": [1, 0, 0, 1]}}
        self.assertEqual(g.get_label_name(1), "a")
        self.assertEqual(g.get_label_color(1), [1, 0, 0, 1])
        self.assertIsNone(g.get_label_name(9))
        self.assertIsNone(g.get_label_color(9))
        g.add_label(2, "b")
        self.assertEqual(g.get_label_name("2"), "b")
        g.set_coord_system("scanner", "mni", np.eye(4))
        self.assertEqual(g.data_space(), "scanner")
        self.assertEqual(g.transformed_space(), "mni")
        self.assertEqual(g.transform_matrix().shape, (4, 4))
        g.metadata = {"a": "b"}
        self.assertEqual(g.metadata, {"a": "b"})
        g.set_metadata("k", "v")
        g.set_metadata("n", "v", level="node")
        self.assertEqual(g.get_metadata("node")["n"], "v")
        self.assertEqual(g.version, "1.0")
        g.add_surface("R", node=node + 1, face=face, properties={"p": [1, 2, 3]})
        g.add_surface("R2", node=node, share_topology_with="R")
        self.assertEqual(g.face("R2").tolist(), [[0, 1, 2]])
        g.set_node(node * 2, anatomy="new")
        g.set_face(face, anatomy="new")
        self.assertEqual(g.nnode("new"), 3)
        c = g.copy()
        self.assertEqual(c.surfaces, g.surfaces)
        self.assertIn("surfaces=", repr(g))
        self.assertIn("Surfaces", str(g))
        g.save(self.path("m.jgii"))
        self.assertEqual(jg.JGifti(self.path("m.jgii")).surfaces, g.surfaces)
        # single surface
        s = jg.JGifti(node=node, face=face, properties={"p": [1, 2, 3]})
        s.labels = {"1": {"Label": "x"}}
        s.metadata = {"m": 1}
        self.assertIn("node=3", repr(s))
        text = str(s)
        self.assertIn("Labels: 1", text)
        self.assertIn("Coord System", text)
        self.assertIn("Metadata", text)
        s.set_node(node)
        s.set_face(face, zero_based=False)
        self.assertEqual(s.face(zero_based=False).tolist(), [[0, 1, 2]])
        s.add_surface("B", face=face)  # moves the direct surface under "default"
        self.assertEqual(sorted(s.surfaces), ["B", "default"])
        s2 = jg.JGifti(node=node, anatomy="A")
        s2.anatomy = None
        s2.set_node(node)
        s2.set_face(face)
        self.assertEqual(s2.nface("A"), 1)
        e = jg.JGifti()
        self.assertEqual(e.nnode(), 0)
        self.assertEqual(e.nface(), 0)
        self.assertEqual(e.property_names(), [])
        self.assertIsNone(e.transform_matrix())
        self.assertIsNone(e.data_space())
        self.assertIsNone(e.transformed_space())
        with self.assertRaises(ValueError):
            e["p"] = [1]
        e.set_metadata("x", "y", level="node")
        e._data = {}
        e.labels = {}
        e.add_label(1, "z")
        e._data = {}
        e.metadata = {"q": 1}
        e._data = {}
        e.set_metadata("q", 2)
        e._data = {}
        e.set_node(node)
        e._data = {}
        e.set_face(face)
        e._data = {}
        e.add_surface("Q", node=node)
        e.data = {"GIFTIData": {"MeshTri3": {"Data": face + 1}}}
        self.assertEqual(e.data["GIFTIData"]["MeshTri3"]["Data"].tolist(), [[1, 2, 3]])
        e["p"] = [1, 2, 3]
        e.data = {"GIFTIData": {"MeshVertex3": {}}}
        e["p"] = [1, 2, 3]
        e.set_coord_system()
        self.assertEqual(e.data_space(), "talairach")


# ============================================================================
# jnifti
# ============================================================================


class TestJnifti(TmpCase):
    def test_readers(self):
        img = np.arange(24, dtype=np.int16).reshape(2, 3, 4)
        for name in ("a.nii", "a.nii.gz"):
            fn = self.path(name)
            jn.savenifti(img, fn)
            np.testing.assert_array_equal(jn.nii2jnii(fn)["NIFTIData"], img)
            self.assertEqual(jn.nii2jnii(fn, "jnii", "niiheader")["hdr"]["dim"][1], 2)
            self.assertEqual(jn.nii2jnii(fn, "jnii", "nii")["img"].shape, (2, 3, 4))
            self.assertEqual(int(jn.niiheader(fn)["hdr"]["dim"][1]), 2)
            np.testing.assert_array_equal(jn.loadjnifti(fn)["NIFTIData"], img)
        with self.assertRaises(ValueError):
            jn.nii2jnii(self.path("a.txt"))
        with self.assertRaises(ValueError):
            jn.niiheader(self.path("a.txt"))
        with self.assertRaises(ValueError):
            jn.loadjnifti(self.path("a.txt"))
        empty = self.path("e.nii")
        open(empty, "w").close()
        with self.assertRaises(ValueError):
            jn.nii2jnii(empty)
        with self.assertRaises(ValueError):
            jn.niiheader(empty)

    def test_analyze_pair(self):
        img = np.arange(8, dtype=np.uint8).reshape(2, 2, 2)
        jn.savenifti(img, self.path("p.nii"))
        with open(self.path("p.nii"), "rb") as f:
            blob = f.read()
        with open(self.path("p.hdr"), "wb") as f:
            f.write(blob[:352])
        with open(self.path("p.img"), "wb") as f:
            f.write(blob[352:])
        np.testing.assert_array_equal(jn.nii2jnii(self.path("p.img"))["NIFTIData"], img)
        np.testing.assert_array_equal(jn.nii2jnii(self.path("p.hdr"))["NIFTIData"], img)
        with gzip.open(self.path("q.hdr.gz"), "wb") as f:
            f.write(blob[:352])
        with gzip.open(self.path("q.img.gz"), "wb") as f:
            f.write(blob[352:])
        np.testing.assert_array_equal(jn.nii2jnii(self.path("q.img.gz"))["NIFTIData"], img)
        self.assertEqual(int(jn.niiheader(self.path("q.img.gz"))["hdr"]["dim"][0]), 3)

    def test_nifti2_bigendian_extension(self):
        img = np.arange(6, dtype=np.float32).reshape(1, 2, 3)
        fn = self.path("n2.nii")
        jn.savenifti(img, fn, "nifti2")
        np.testing.assert_array_equal(jn.nii2jnii(fn)["NIFTIData"], img)
        # (a one-element array: int() of it is an error from numpy 2.5)
        self.assertEqual(int(np.asarray(jn.niiheader(fn)["hdr"]["sizeof_hdr"]).ravel()[0]), 540)
        gz = self.path("n2.nii.gz")
        jn.savenifti(img, gz, "nifti2")
        np.testing.assert_array_equal(jn.nii2jnii(gz)["NIFTIData"], img)
        # a big-endian NIfTI-1 file with one header extension
        hdr = jn.nifticreate(img, headeronly=True)
        hdr["vox_offset"] = np.array(352 + 16, dtype=hdr["vox_offset"].dtype)
        hdr["extension"] = np.array([1, 0, 0, 0], dtype=hdr["extension"].dtype)
        le = b"".join(hdr[k].tobytes() for k in hdr)
        be = b"".join(
            hdr[k].byteswap().tobytes() if hdr[k].dtype.itemsize > 1 else hdr[k].tobytes()
            for k in hdr
        )
        ext_le = struct.pack("<II", 16, 6) + b"abcdefgh"
        ext_be = struct.pack(">II", 16, 6) + b"abcdefgh"
        for name, head, ext, data in (
            ("le.nii", le, ext_le, img.tobytes(order="F")),
            ("be.nii", be, ext_be, img.astype(">f4").tobytes(order="F")),
        ):
            fn = self.path(name)
            with open(fn, "wb") as f:
                f.write(head + ext + data)
            j = jn.nii2jnii(fn)
            self.assertEqual(j["NIFTIExtension"][0]["Type"], 6)
            np.testing.assert_array_equal(np.asarray(j["NIFTIData"], dtype=np.float32), img)
            self.assertEqual(int(jn.niiheader(fn)["hdr"]["dim"][0]), 3)
            with gzip.open(fn + ".gz", "wb") as f:
                f.write(head + ext + data)
            self.assertEqual(jn.nii2jnii(fn + ".gz")["NIFTIExtension"][0]["Size"], 8)
        # truncated payload
        fn = self.path("short.nii")
        with open(fn, "wb") as f:
            f.write(le + ext_le + img.tobytes()[:-4])
        with self.assertRaises(ValueError):
            jn.nii2jnii(fn)
        with open(fn, "wb") as f:
            f.write(le[:200])
        with self.assertRaises(ValueError):
            jn.niiheader(fn)

    def test_jnii2nii_and_create(self):
        img = np.arange(6, dtype=np.uint8).reshape(2, 3)
        j = jn.nii2jnii(self._nii(img))
        j["NIFTIExtension"] = [{"Size": 8, "Type": 6, "x0x5F_ByteStream_": b"12345678"}]
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            nii = jn.jnii2nii(j, self.path("out.nii"))
        self.assertTrue(any("extension count" in str(x.message) for x in w))
        np.testing.assert_array_equal(jn.nii2jnii(self.path("out.nii"))["NIFTIData"], img)
        jn.savejnifti(j, self.path("o.jnii"))
        self.assertIn("NIFTIHeader", jn.loadjnifti(self.path("o.jnii")))
        np.testing.assert_array_equal(jn.jnii2nii(self.path("o.jnii"))["img"], img)
        if HAVE_BJDATA:
            jn.savejnifti(j, self.path("o.bnii"))
            self.assertIn("NIFTIHeader", jn.loadjnifti(self.path("o.bnii")))
        with self.assertRaises(ValueError):
            jn.savejnifti(j, self.path("o.txt"))
        with self.assertRaises(ValueError):
            jn.jnii2nii(None)
        j["NIFTIHeader"]["NIIFormat"] = "ni2"  # its NIIHeaderSize (348) is not copied
        self.assertEqual(int(jn.jnii2nii(j)["hdr"]["sizeof_hdr"]), 540)
        # nifticreate set no bitpix
        self.assertEqual(int(np.ravel(jn.nifticreate(img)["hdr"]["bitpix"])[0]), 8)
        self.assertEqual(
            int(np.ravel(jn.nifticreate(np.ones(2, np.float32))["hdr"]["bitpix"])[0]), 32
        )
        # regression: jnifticreate(img) raised KeyError, there was no NIFTIHeader
        c = jn.jnifticreate(img, "Description", "test")
        self.assertEqual(c["NIFTIHeader"]["Dim"], (2, 3))
        self.assertEqual(c["NIFTIHeader"]["Description"], "test")
        self.assertEqual(jn.jnifticreate(np.ones(2))["NIFTIHeader"]["BitDepth"], 64)
        with self.assertRaises(ValueError):
            jn.jnifticreate([1, 2])
        self.assertNotIn("NIFTIHeader", jn.jnifticreate())
        jn.savejnii(c, self.path("c.jnii"))
        if HAVE_BJDATA:
            jn.savebnii(c, self.path("c.bnii"))
        with self.assertRaises(ValueError):
            jn.nifticreate(np.ones(2, dtype=np.complex64))
        nii = jn.nifticreate({"hdr": jn.nifticreate(img, headeronly=True), "img": img})
        self.assertEqual(nii["img"].shape, (2, 3))
        with self.assertRaises(ValueError):
            jn.savenifti(img, self.path("x.nii"), {"bad": np.zeros(3, np.uint8)})

    def test_jnii2nii_header_follows_data(self):
        # regressions: a result written with its input's header (siamize, 2026-12)
        def raw(fn):
            with open(fn, "rb") as f:
                b = f.read()
            return b, np.frombuffer(b[76:108], "<f4"), np.frombuffer(b[108:112], "<f4")[0]

        img = np.arange(4 * 5 * 6, dtype=np.uint8).reshape(4, 5, 6, order="F")
        aff = [[0.9, 0, 0, -10], [0, 1.1, 0, 20], [0, 0, 1.3, -5]]
        src = jn.jnifticreate(img, "VoxelSize", [0.9, 1.1, 1.3], "Affine", aff)
        ext = [{"Size": 5, "Type": 4, "x0x5F_ByteStream_": b"hello"}]
        src["NIFTIExtension"] = ext
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            jn.jnii2nii(src, self.path("e.nii"))
        b, pixdim, voxoffset = raw(self.path("e.nii"))
        # all the voxel sizes (the last was dropped), qfac +1 (was len(VoxelSize))
        np.testing.assert_allclose(pixdim[:4], [1, 0.9, 1.1, 1.3], rtol=1e-6)
        # the extension is written, and vox_offset points past it
        self.assertEqual(b[348], 1)
        self.assertEqual(voxoffset, 352 + 16)
        self.assertEqual(b[344:348], b"n+1\x00")  # NIIFormat "jnifti" is not the magic
        back = jn.nii2jnii(self.path("e.nii"))
        np.testing.assert_array_equal(back["NIFTIData"], img)
        self.assertEqual(bytes(back["NIFTIExtension"][0]["x0x5F_ByteStream_"])[:5], b"hello")
        np.testing.assert_allclose(back["NIFTIHeader"]["Affine"], aff, rtol=1e-6)

        # a header read from a file with an extension, now on data without one
        back.pop("NIFTIExtension")
        tpm = np.random.rand(4, 5, 6, 3).astype(np.float32)  # and of another size and type
        back["NIFTIData"] = tpm
        jn.jnii2nii(back, self.path("t.nii.gz"))
        t = jn.nii2jnii(self.path("t.nii.gz"))
        np.testing.assert_array_equal(t["NIFTIData"], tpm)
        self.assertEqual(t["NIFTIHeader"]["DataType"], "single")
        self.assertEqual(int(np.ravel(t["NIFTIHeader"]["NIIByteOffset"])[0]), 352)
        self.assertNotIn("NIFTIExtension", t)
        np.testing.assert_allclose(t["NIFTIHeader"]["VoxelSize"][:3], [0.9, 1.1, 1.3], rtol=1e-6)

        # a float volume from jnifticreate (its DataType was "float32", not a NIfTI name)
        c = jn.jnifticreate(tpm)
        self.assertEqual(c["NIFTIHeader"]["DataType"], "single")
        jn.jnii2nii(c, self.path("c.nii"))
        np.testing.assert_array_equal(jn.nii2jnii(self.path("c.nii"))["NIFTIData"], tpm)
        self.assertEqual(
            int(np.ravel(jn.nii2jnii(self.path("c.nii"))["NIFTIHeader"]["SForm"])[0]), 1
        )

        # an extension with a corrupt (zero) esize ends the scan instead of looping forever
        bad = bytearray(b)
        bad[352:356] = (0).to_bytes(4, "little")
        with open(self.path("z.nii"), "wb") as f:
            f.write(bad)
        np.testing.assert_array_equal(jn.nii2jnii(self.path("z.nii"))["NIFTIData"], img)

    def test_nii_affine_and_scaling(self):
        def write(img, **fields):
            hdr = jn.nifticreate(img)["hdr"]
            for k, v in fields.items():
                hdr[k] = np.array(np.ravel(v), dtype=hdr[k].dtype)
            fn = self.path("q.nii")
            jn.savenifti(img, fn, hdr)
            return fn

        img = np.arange(2 * 3 * 4, dtype=np.int16).reshape(2, 3, 4, order="F") - 5
        s = np.sqrt(0.5)  # 90 degrees about z, qfac -1
        q = dict(sform_code=0, qform_code=1, quatern_b=0, quatern_c=0, quatern_d=s)
        q.update(qoffset_x=10, qoffset_y=20, qoffset_z=30, pixdim=[-1, 2, 3, 4, 0, 0, 0, 0])
        fn = write(img, **q)
        want = [[0, -3, 0, 10], [2, 0, 0, 20], [0, 0, -4, 30]]
        np.testing.assert_allclose(jn.nii2jnii(fn)["NIFTIHeader"]["Affine"], want, atol=1e-6)
        # no sform/qform: diag(pixdim), no offset
        fn = write(img, sform_code=0, qform_code=0, pixdim=[1, 2, 3, 4, 0, 0, 0, 0])
        np.testing.assert_allclose(
            jn.nii2jnii(fn)["NIFTIHeader"]["Affine"], [[2, 0, 0, 0], [0, 3, 0, 0], [0, 0, 4, 0]]
        )
        # a signed short is read as int16 (was uint16)
        self.assertEqual(np.asarray(jn.nii2jnii(fn)["NIFTIData"]).dtype, np.int16)

        # scl_slope/scl_inter: applied only when asked; the header follows
        fn = write(img, scl_slope=0.5, scl_inter=-1)
        raw = jn.nii2jnii(fn)
        np.testing.assert_array_equal(raw["NIFTIData"], img)
        sc = jn.loadnifti(fn, applyscale=True)
        np.testing.assert_allclose(sc["NIFTIData"], img * 0.5 - 1)
        self.assertEqual(np.asarray(sc["NIFTIData"]).dtype, np.float32)
        self.assertEqual(sc["NIFTIHeader"]["DataType"], "single")
        self.assertEqual(float(np.ravel(sc["NIFTIHeader"]["ScaleSlope"])[0]), 1)
        self.assertEqual(float(np.ravel(sc["NIFTIHeader"]["ScaleOffset"])[0]), 0)
        # slope 0 means no scaling
        fn = write(img, scl_slope=0, scl_inter=7)
        np.testing.assert_array_equal(jn.loadnifti(fn, applyscale=True)["NIFTIData"], img)

    def _nii(self, img):
        fn = self.path("src.nii")
        jn.savenifti(img, fn)
        return fn

    def test_codemap_format_memmap(self):
        self.assertEqual(jn.niiformat("")[0][2], jn.niiformat("nifti1")[0][2])
        with self.assertRaises(ValueError):
            jn.niiformat("nifti9")
        with self.assertRaises(ValueError):
            jn.niicodemap("nope", 1)
        self.assertEqual(jn.niicodemap("intent", np.array([0])), jn.niicodemap("intent", 0))
        self.assertEqual(jn.niicodemap("intent", np.int16(0)), jn.niicodemap("intent", 0))
        with self.assertRaises(ValueError):
            jn.niicodemap("intent", 99999)
        with self.assertRaises(ValueError):
            jn.niicodemap("intent", "no such name")
        name = jn.niicodemap("intent", 0)
        self.assertEqual(jn.niicodemap("intent", name), 0)
        with self.assertRaises(TypeError):
            jn.memmapstream("text", [])
        with self.assertRaises(TypeError):
            jn.memmapstream(np.zeros(2, np.float32), [])
        with self.assertRaises(ValueError):
            jn.memmapstream(b"x", [[1, 2]])
        out = jn.memmapstream(
            np.array([1, 2, 3], np.uint8), [["uint8", (2,), "a"], ["uint8", (4,), "b"]]
        )
        self.assertEqual(list(out.keys()), ["a"])
        self.assertEqual(jn.bytematch({}, "x", np.zeros(3, np.int16)).tolist(), [0, 0, 0])
        self.assertEqual(
            jn.bytematch({"x": [1, 2, 3, 4]}, "x", np.zeros(2, np.int16)).tolist(), [1, 2]
        )
        self.assertEqual(
            jn.bytematch({"x": "ab"}, "x", np.zeros(4, np.uint8)).tolist(), [97, 98, 0, 0]
        )
        self.assertEqual(
            jn.readheadbytes(self._nii(np.ones(2, np.uint8)), 4)[:4], b"\\\x01\x00\x00"
        )


# ============================================================================
# njcouch
# ============================================================================

import urllib.error
import jdata.njcouch as njcouch
import jdata.njcas as njcas
import jdata.njbids as njbids
from jdata.njcas import CAS


class _Res(object):
    def __init__(self, status, payload):
        self.status = status
        self.payload = payload

    def read(self):
        return self.payload

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


class FakeServer(object):
    """Routes (method, path-prefix) to responses; records the requests"""

    def __init__(self, routes):
        self.routes = routes
        self.calls = []

    def __call__(self, req, timeout=None, context=None):
        path = req.full_url.split("5984", 1)[-1]
        self.calls.append((req.get_method(), path, req.data))
        for (method, prefix), answers in self.routes.items():
            if method == req.get_method() and (
                path == prefix if prefix == "/" else path.startswith(prefix)
            ):
                ans = (
                    answers.pop(0)
                    if isinstance(answers, list) and len(answers) > 1
                    else (answers[0] if isinstance(answers, list) else answers)
                )
                if isinstance(ans, Exception):
                    raise ans
                status, body = ans
                if status >= 400:
                    raise urllib.error.HTTPError(req.full_url, status, "err", {}, io.BytesIO(body))
                return _Res(status, body)
        raise urllib.error.HTTPError(
            req.full_url, 404, "missing", {}, io.BytesIO(b'{"error":"not_found"}')
        )


class TestNjcouch(TmpCase):
    def couch(self, routes, **kw):
        server = FakeServer(routes)
        p = mock.patch.object(njcouch.urllib.request, "urlopen", server)
        p.start()
        self.addCleanup(p.stop)
        sl = mock.patch.object(njcouch.time, "sleep")
        sl.start()
        self.addCleanup(sl.stop)
        return njcouch.CouchDB(**kw), server

    def test_construct(self):
        c = njcouch.CouchDB("http://u:p@localhost:5984/")
        self.assertEqual((c.user, c.password, c.url), ("u", "p", "http://localhost:5984"))
        c = njcouch.CouchDB("http://u@host", verify=False)
        self.assertIsNotNone(c._ctx)
        netrc_file = self.write("netrc", "machine nj login bob password pw\n")
        os.chmod(netrc_file, 0o600)
        with mock.patch.dict(os.environ, {"HOME": self.tmp, "NETRC": netrc_file}):
            os.rename(netrc_file, self.path(".netrc"))
            c = njcouch.CouchDB("http://localhost:5984", netrc_machine="nj")
            self.assertEqual(c.user, "bob")
            c = njcouch.CouchDB("http://localhost:5984", netrc_machine="other")
            self.assertIsNone(c.user)
        with mock.patch.object(njcouch.netrc, "netrc", side_effect=OSError("none")):
            self.assertIsNone(njcouch.CouchDB("http://h", netrc_machine="nj").user)

    def test_requests(self):
        routes = {
            ("GET", "/_session"): [(200, b'{"userCtx": {"name": "a"}}')],
            ("GET", "/_membership"): [(200, b"{}")],
            ("GET", "/_all_dbs"): [(200, b'["a"]')],
            ("GET", "/_up"): [(200, b"")],
            ("PUT", "/new"): [(201, b'{"ok": true}')],
            ("PUT", "/old"): [(412, b'{"error": "exists"}')],
            ("PUT", "/bad"): [(403, b"not json")],
            ("DELETE", "/db/doc?rev"): [(200, b'{"ok": true}')],
            ("DELETE", "/db"): [(200, b'{"ok": true}')],
            ("PUT", "/db/_security"): [(200, b'{"ok": true}')],
            ("GET", "/db/_security"): [(200, b'{"admins": {}}')],
            ("GET", "/db/_all_docs"): [(200, b'{"rows": []}')],
            ("GET", "/db/_changes"): [(200, b'{"results": []}')],
            ("GET", "/db/_design/qq/_view/v"): [(200, b'{"total_rows": 3}')],
            ("GET", "/db/_design/qq"): [(200, b'{"_rev": "1-a"}')],
            ("PUT", "/db/_design/qq"): [(201, b'{"ok": true}')],
            ("PUT", "/db/_design/bad"): [(400, b'{"error": "bad"}')],
            ("POST", "/db/_design/qq/_update/replace/ok"): [(201, b'{"ok": true}')],
            ("POST", "/db/_design/qq/_update/replace/bad"): [(400, b'{"error": "bad"}')],
            ("GET", "/db/doc"): [(200, b'{"_rev": "2-b"}')],
            ("PUT", "/db/doc"): [(201, b'{"ok": true}')],
            ("PUT", "/db/fail"): [(409, b'{"error": "conflict"}')],
            ("GET", "/db"): [(200, b'{"doc_count": 1}')],
            ("GET", "/"): [(200, b'{"couchdb": "Welcome"}')],
        }
        c, server = self.couch(
            routes, url="http://localhost:5984", user="u", password="p", retries=1
        )
        self.assertEqual(c.welcome()["couchdb"], "Welcome")
        self.assertEqual(c.session()["userCtx"]["name"], "a")
        self.assertTrue(c.is_server_admin())
        self.assertEqual(c.all_dbs(), ["a"])
        self.assertTrue(c.db_exists("db"))
        self.assertFalse(c.db_exists("nope"))
        self.assertEqual(c.db_info("db")["doc_count"], 1)
        self.assertTrue(c.create_db("new")["ok"])
        self.assertTrue(c.create_db("old")["existed"])
        with self.assertRaises(njcouch.CouchError) as cm:
            c.create_db("bad")
        self.assertEqual(cm.exception.body, {"raw": "not json"})
        self.assertTrue(c.delete_db("db")["ok"])
        c.set_security("db", admins=["a"])
        self.assertIn("admins", c.get_security("db"))
        self.assertEqual(c.get_doc("db", "doc", revs="true")["_rev"], "2-b")
        self.assertTrue(c.doc_exists("db", "doc"))
        self.assertTrue(c.push("db", "ok", {"a": 1})["ok"])
        with self.assertRaises(njcouch.CouchError):
            c.push("db", "bad", {"a": 1})
        fn = self.write("d.json", '{"a": 1}')
        self.assertTrue(c.push_file("db", "ok", fn)["ok"])
        with self.assertRaises(njcouch.CouchError):
            c.push_file("db", "bad", fn)
        self.assertTrue(c.put_doc("db", "doc", {"x": 1})["ok"])
        self.assertTrue(c.put_doc("db", "doc", {"x": 1, "_rev": "3-c"})["ok"])
        self.assertTrue(c.put_doc("db", "doc", {"x": 1}, rev="4")["ok"])
        with self.assertRaises(njcouch.CouchError):
            c.put_doc("db", "fail", {"x": 1})
        self.assertTrue(c.delete_doc("db", "doc")["ok"])
        self.assertEqual(c.all_docs("db", limit=1), {"rows": []})
        self.assertEqual(c.all_docs("db"), {"rows": []})
        self.assertTrue(c.put_design("db", {"views": {}, "_rev": "x"})["ok"])
        with self.assertRaises(njcouch.CouchError):
            c.put_design("db", {}, name="bad")
        self.assertEqual(c.get_design("db")["_rev"], "1-a")
        self.assertEqual(c.view("db", "v", key=[1], stale="ok")["total_rows"], 3)
        self.assertEqual(c.warm_view("db", "v")["total"], 3)
        self.assertTrue(c.alive())
        self.assertEqual(c.changes("db", limit=5), {"results": []})
        self.assertTrue(any("Authorization" not in str(x) for x in server.calls))

    def test_retries_and_errors(self):
        routes = {
            ("GET", "/busy"): [(503, b'{"error": "busy"}'), (200, b'{"ok": 1}')],
            ("GET", "/down"): [(500, b"{}")],
            ("GET", "/flaky"): [urllib.error.URLError("reset"), (200, b"{}")],
            ("GET", "/dead"): [OSError("gone")],
            ("POST", "/big"): [urllib.error.URLError("reset")],
            ("GET", "/_up"): [urllib.error.URLError("gone")],
        }
        c, server = self.couch(routes, url="http://localhost:5984", retries=1, retry_body_limit=2)
        self.assertEqual(c.request("GET", "/busy"), (200, {"ok": 1}))
        self.assertEqual(c.request("GET", "/down")[0], 500)
        self.assertEqual(c.request("GET", "/flaky"), (200, {}))
        with self.assertRaises(njcouch.CouchError):
            c.request("GET", "/dead")
        with self.assertRaises(njcouch.CouchError):
            c.request("POST", "/big", body={"large": "x" * 10})
        self.assertFalse(c.alive())
        c0, _ = self.couch(routes, url="http://localhost:5984", retries=-1)
        self.assertEqual(c0.request("GET", "/x"), (0, {"error": "unreachable"}))

    def test_design_from_dir(self):
        d = self.path("design")
        os.makedirs(d)
        for name, code in (
            ("view_a.js", "map"),
            ("reduce_a.js", "red"),
            ("update_u.js", "up"),
            ("filter_f.js", "flt"),
            ("validate_doc_update.js", "val"),
            ("notes.txt", "x"),
            ("other.js", "skip"),
        ):
            self.write(os.path.join("design", name), code)
        ddoc = njcouch.design_from_dir(d)
        self.assertEqual(ddoc["views"]["a"], {"map": "map", "reduce": "red"})
        self.assertEqual(ddoc["updates"]["u"], "up")
        self.assertEqual(ddoc["filters"]["f"], "flt")
        self.assertEqual(ddoc["validate_doc_update"], "val")


# ============================================================================
# njcas
# ============================================================================


class TestNjcas(TmpCase):
    def test_keys(self):
        self.assertIsNone(njcas.annex_key_from_target(""))
        self.assertIsNone(njcas.annex_key_info(""))
        self.assertIsNone(njcas.annex_key_info("not a key"))
        self.assertIsNone(njcas.annex_key(self.write("plain", "x")))
        with self.assertRaises(ValueError):
            CAS(self.path("c"), mode="weird")

    def test_memo_failures(self):
        import sqlite3

        cas = CAS(self.path("c"), memo=True)
        self.assertEqual(cas.memo_count(), 0)

        class BadConn(object):
            def execute(self, *a):
                raise sqlite3.Error("locked")

            def commit(self):
                raise sqlite3.Error("locked")

            def close(self):
                pass

        cas._local.conn = BadConn()
        self.assertIsNone(cas.memo_get("k"))
        cas.memo_put("k", "d", 1)
        self.assertEqual(cas.memo_count(), -1)
        cas._local.pending = 3
        cas.flush()
        cas._local.pending = 2
        cas.close()
        self.assertGreater(cas.stats["memo_errors"], 0)
        nomemo = CAS(self.path("c2"), memo=False)
        self.assertEqual(nomemo.memo_count(), 0)
        nomemo.memo_put("k", "d", 1)
        with mock.patch.object(njcas.sqlite3, "connect", side_effect=sqlite3.Error("busy")):
            failed = CAS(self.path("c3"))
        self.assertFalse(failed._use_memo)

        class CloseFails(object):
            def execute(self, *a):
                raise sqlite3.Error("x")

            def close(self):
                raise sqlite3.Error("y")

        with mock.patch.object(njcas.sqlite3, "connect", return_value=CloseFails()):
            self.assertFalse(CAS(self.path("c4"))._init_memo())

    def test_store_modes(self):
        src = self.write("payload.bin", "some bytes")
        for mode in ("symlink", "copy", "link", "none"):
            cas = CAS(self.path("cas_" + mode), mode=mode, memo=False)
            digest, size = cas.put(src)
            self.assertEqual(size, 10)
            self.assertEqual(cas.has(digest), mode != "none")
            d2, _ = cas.put_bytes("in memory")
            cas.put_bytes("in memory")
            cas.put_derived(digest, b"encoded", "_zlib.bnii")
            self.assertFalse(cas.put_derived(digest, b"encoded", "_zlib.bnii")[1])
            self.assertIn("hash=", cas.url(digest))
        cas = CAS(self.path("cas_fallback"), memo=False)
        with mock.patch.object(njcas.os, "link", side_effect=OSError("cross-device")):
            digest, _ = cas.put(src)
        self.assertTrue(cas.has(digest))
        cas.put(src)  # already there
        with mock.patch.object(njcas.os, "replace", side_effect=FileExistsError), mock.patch.object(
            njcas.os, "unlink", side_effect=OSError("busy")
        ):
            cas2 = CAS(self.path("cas_race"), memo=False)
            cas2.put(src)
            cas2.put_bytes(b"race")
            cas2.put_derived("ab" * 32, b"x", ".y")

    def test_annex_and_sampling(self):
        cas = CAS(self.path("cas"), annex_hash=True)
        self.assertIsNone(cas.annex_digest("MD5-s1--zz"))
        self.assertIsNone(cas.annex_digest("XYZE-s1--" + "a" * 32))
        self.assertIsNone(cas.annex_digest("MD5E-s1--abc.nii"))
        self.assertIsNone(cas.annex_digest("MD5E-s1--" + "g" * 32))
        self.assertIsNone(cas.annex_digest("MD5E--" + "a" * 32))
        for i in range(5):
            cas.put_bytes("object %d" % i)
        self.assertEqual(len(cas.sample_objects(3)), 3)
        self.assertEqual(len(cas.sample_objects(50)), 5)
        report = cas.verify(sample=2)
        self.assertEqual(report["checked"], 2)
        bad = cas.objpath("ab" * 32)
        os.makedirs(os.path.dirname(bad), exist_ok=True)
        with open(bad, "w") as f:
            f.write("corrupt")
        self.assertEqual(len(cas.verify()["bad"]), 1)
        with mock.patch.object(njcas.os, "listdir", side_effect=OSError("gone")):
            self.assertEqual(cas.sample_objects(2), [])
        real = os.listdir

        def flaky(p):
            if p != cas.objroot:
                raise OSError("gone")
            return real(p)

        with mock.patch.object(njcas.os, "listdir", flaky):
            self.assertEqual(cas.sample_objects(2), [])
        depth = {"n": 0}

        def flaky2(p):
            if p.count(os.sep) - cas.objroot.count(os.sep) == 2:
                raise OSError("gone")
            return real(p)

        with mock.patch.object(njcas.os, "listdir", flaky2):
            self.assertEqual(cas.sample_objects(2), [])
        cas.close()


# ============================================================================
# njbids
# ============================================================================


class TestNjbids(TmpCase):
    def build(self):
        ds = self.path("db", "ds001")
        w = lambda rel, text, mode="w": self.write(os.path.join("db", "ds001", rel), text, mode)
        w(
            "dataset_description.json",
            '{"Name": "T", "BIDSVersion": "1.8.0", "DatasetDOI": "10.1/x"}',
        )
        w("participants.tsv", "participant_id\tage\nsub-01\t20\n")
        w("README", "readme")
        w("CHANGES", "x" * 400)
        w("bom.json", '﻿{"a": 1}')
        w("comma.json", '{"a": 1,}')
        w("broken.json", "{not json")
        w("big.json", json.dumps({"v": list(range(200))}))
        w("t.tsv", "a\tb\n1\t2\n")
        w("big.tsv", "a\tb\n" + "1\t2\n" * 200)
        w("bad.tsv", "\x00")
        w("d.bval", "0 1000\n")
        w("big.bval", " ".join(["1000"] * 200) + "\n")
        w("v.mat", "/NumWaves 1\n/Matrix\n1\n")
        w("junk.mat", "not a vest file at all")
        w("sub-01/eeg/x.edf", "x")
        write_edf(os.path.join(ds, "sub-01", "eeg", "sub-01_eeg.edf"))
        write_brainvision(os.path.join(ds, "sub-01", "eeg", "sub-01_bv.vhdr"))
        w("sub-01/eeg/sub-01_bv.vmrk", "[Marker Infos]\nMk1=a,b,1,1,0\n")
        w("sub-01/eeg/eyelink.edf", "NOTANEDF" * 40)
        os.makedirs(os.path.join(ds, "sub-01", "anat"))
        jn.savenifti(
            np.arange(8, dtype=np.uint8).reshape(2, 2, 2),
            os.path.join(ds, "sub-01", "anat", "t1.nii"),
        )
        node = np.zeros((3, 3), np.float32)
        jg.savegifti(
            jg.jgifticreate(node, np.array([[0, 1, 2]])),
            os.path.join(ds, "sub-01", "anat", "s.gii"),
        )
        if HAVE_SCIPY:
            from scipy.io import savemat

            savemat(os.path.join(ds, "m.mat"), {"a": np.ones(3)})
            savemat(
                os.path.join(ds, "sub-01", "eeg", "e.set"),
                {
                    "EEG": {
                        "nbchan": 1,
                        "pnts": 3,
                        "trials": 1,
                        "srate": 10.0,
                        "data": np.ones((1, 3)),
                    }
                },
            )
        if HAVE_H5PY:
            with h5py.File(os.path.join(ds, "x.h5"), "w") as h:
                h.create_dataset("a", data=np.arange(3))
            with h5py.File(os.path.join(ds, "x73.mat"), "w", userblock_size=512) as h:
                h.create_dataset("a", data=np.arange(3))
            from jdata.h5 import snirfcreate
            from jdata.jfile import savesnirf

            os.makedirs(os.path.join(ds, "sub-01", "nirs"))
            savesnirf(snirfcreate(), os.path.join(ds, "sub-01", "nirs", "s.snirf"))
        os.makedirs(os.path.join(ds, "sub-01", "meg", "x.ds"))
        w("sub-01/meg/x.ds/junk.txt", "not ctf")
        os.makedirs(os.path.join(ds, "sub-01", "ieeg", "y.mefd"))
        w("sub-01/meg/z.fif", "not fiff")
        w("derivatives/pipe/out.json", '{"r": 1}')
        w("sourcedata/raw.dat", "raw")
        w("code/run.m", "disp(1)")
        os.symlink(
            ".git/annex/objects/Xx/yy/MD5E-s4--%s.nii.gz/MD5E-s4--%s.nii.gz" % ("a" * 32, "a" * 32),
            os.path.join(ds, "annexed.nii.gz"),
        )
        os.symlink("/nowhere/at/all", os.path.join(ds, "dangling.txt"))
        return ds

    def test_convert(self):
        ds = self.build()
        aidir = self.path("ai")
        os.makedirs(aidir)
        self.write(
            os.path.join("ai", "ds001.ai.json"),
            json.dumps({".datainfo": {"AISummary": "s", "Empty": ""}}),
        )
        cas = CAS(self.path("cas"))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = njbids.bids2json(
                ds,
                cas=cas,
                max_json=500,
                max_tsv=500,
                max_text=100,
                max_bvec=100,
                max_doc=2500,
                encode=("nii", "gii", "eeg", "snirf", "mat", "ctf", "mef3", "fiff"),
                ai_summary=aidir,
                hash_threads=2,
                max_leaf_offloads=1,
                couch_url="http://couch/",
            )
        doc = res["doc"]
        self.assertEqual(doc[".neurojson"]["AISummary"], "s")
        self.assertTrue(res["stats"]["offloaded"])
        self.assertIn("derivatives", res["split"])
        self.assertTrue(res["errors"])
        cas.close()
        # defaults, no budget, references only
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = njbids.bids2json(ds, casroot=self.path("cas2"), max_encode=1, encode=("nii",))
        self.assertEqual(res["doc"]["bom.json"], {"a": 1})
        self.assertEqual(res["doc"]["comma.json"], {"a": 1})
        self.assertEqual(res["doc"]["broken.json"], "{not json")
        with mock.patch.dict(os.environ, {"NEUROJSON_CAS_ROOT": ""}):
            with self.assertRaises(ValueError):
                njbids.bids2json(ds)

    def test_helpers(self):
        self.assertEqual(
            njbids._plain(
                {
                    1: np.float32("nan"),
                    "b": np.bool_(True),
                    "c": b"x",
                    "d": float("inf"),
                    "e": (np.int8(1),),
                }
            ),
            {"1": None, "b": True, "c": "x", "d": None, "e": [1]},
        )
        with self.assertRaises(ValueError):
            njbids._loads_tolerant("{bad")
        with self.assertRaises(ValueError):
            njbids._loads_tolerant('{"a": [1,,]}')
        with mock.patch.object(njbids.subprocess, "run", side_effect=OSError("no git")):
            self.assertEqual(njbids._git(self.tmp, "status"), "")
        self.assertIsNone(njbids.ai_summary(None, "x"))
        self.write("a.ai.json", "[1]")  # regression: a non-object file raised AttributeError
        self.assertIsNone(njbids.ai_summary(self.tmp, "a"))
        self.write("b.ai.json", '{"k": "v"}')
        self.assertEqual(njbids.ai_summary(self.tmp, "b"), {"k": "v"})
        self.assertEqual(njbids._load_description(self.path("none")), {})

    def test_git_versions(self):
        import shutil
        import subprocess

        if not shutil.which("git"):
            self.skipTest("git not available")
        ds = self.path("gitds")
        os.makedirs(ds)
        self.write(os.path.join("gitds", "dataset_description.json"), '{"Name": "G"}')
        env = dict(
            os.environ,
            GIT_AUTHOR_NAME="t",
            GIT_AUTHOR_EMAIL="t@t",
            GIT_COMMITTER_NAME="t",
            GIT_COMMITTER_EMAIL="t@t",
            HOME=self.tmp,
        )
        run = lambda *a: subprocess.run(["git", "-C", ds] + list(a), env=env, capture_output=True)
        run("init", "-q")
        run("add", ".")
        run("commit", "-q", "-m", "x")
        run("tag", "1.0.0")
        run("tag", "notsemver")
        self.assertEqual(njbids.dataset_tags(ds), ["1.0.0"])
        self.assertEqual(njbids.dataset_version(ds)["Version"], "1.0.0")


# ============================================================================
# MEG/iEEG containers
# ============================================================================

import jdata.jctf as jctf
import jdata.jmef3 as jmef3
import jdata.jfiff as jfiff


class TestContainers(TmpCase):
    def test_ctf_errors(self):
        with self.assertRaises(ValueError):
            jctf.ctf2jctf(self.path("missing.ds"))
        os.makedirs(self.path("e.ds"))
        with self.assertRaises(ValueError):
            jctf.ctf2jctf(self.path("e.ds"))
        with self.assertRaises(ValueError):
            jctf.ctfinfo(self.path("e.ds"))
        with self.assertRaises(ValueError):
            jctf.jctf2ctf({"CTFData": {}, "CTFSource": {}}, self.path("o.ds"))

    def test_ctf_parts_and_roundtrip(self):
        from testmeg import write_ctf

        ds = self.path("r.ds")
        write_ctf(ds)
        meg4 = [f for f in os.listdir(ds) if f.endswith(".meg4")][0]
        with open(os.path.join(ds, meg4), "rb") as f:
            blob = f.read()
        with open(os.path.join(ds, meg4.replace(".meg4", ".1_meg4")), "wb") as f:
            f.write(blob[:8])  # a continuation part holding only its magic
        self.write(os.path.join("r.ds", "notes.txt"), "x")
        j = jctf.ctf2jctf(ds)
        self.assertIn("CTFData", j)
        out = self.path("o.ds")
        written = jctf.jctf2ctf(j, out)
        self.assertTrue(written)
        os.remove(os.path.join(ds, meg4))
        os.remove(os.path.join(ds, meg4.replace(".meg4", ".1_meg4")))
        with self.assertRaises(ValueError):
            jctf.ctf2jctf(ds)

    def test_mef3_records(self):
        from testmeg import write_mef3

        mefd = self.path("s.mefd")
        write_mef3(mefd)
        self.write(os.path.join("s.mefd", "session.rdat"), "records")
        os.makedirs(os.path.join(mefd, "notachannel"))
        os.makedirs(os.path.join(mefd, "LAA1.timd", "notaseg"))
        j = jmef3.mef32jmef3(mefd)
        self.assertIn("session.rdat", j["MEF3Data"]["records"])
        written = jmef3.jmef32mef3(j, self.path("o.mefd"))
        self.assertIn("session.rdat", written)
        self.assertEqual(len(jmef3._sha256(os.path.join(mefd, "session.rdat"))), 64)

    def test_mef3_errors(self):
        with self.assertRaises(ValueError):
            jmef3.mef32jmef3(self.path("missing.mefd"))
        with self.assertRaises(ValueError):
            jmef3._universal_header(b"short")


if __name__ == "__main__":
    unittest.main()

"""@package docstring
Encoding and decoding python native data structures as
portable JData-spec annotated dict structure

Copyright (c) 2019-2026 Qianqian Fang <q.fang at neu.edu>
"""

__all__ = [
    "encode",
    "decode",
    "jdataencode",
    "jdatadecode",
    "jdtype",
    "jsonfilter",
    "auto_chunks",
    "zlibencode",
    "zlibdecode",
    "gzipencode",
    "gzipdecode",
    "lzmaencode",
    "lzmadecode",
    "lz4encode",
    "lz4decode",
    "base64encode",
    "base64decode",
]

##====================================================================================
## dependent libraries
##====================================================================================

import numpy as np
import copy
import math
import struct
import zlib
import base64
import os
import re
from .jpath import jsonpath
import lzma
from collections import OrderedDict
from . import jtypes as _jtypes

_PLAIN = _jtypes._PLAIN
_NDARRAY = np.ndarray

##====================================================================================
## global variables
##====================================================================================

""" @brief Mapping Numpy data types to JData data types
complex-valued data are reflected in the doubled data size
"""

jdtype = {
    "float32": "single",
    "float64": "double",
    "float_": "double",
    "bool": "logical",
    "byte": "int8",
    "short": "int16",
    "ubyte": "uint8",
    "ushort": "uint16",
    "int_": "int32",
    "uint": "uint32",
    "complex_": "double",
    "complex128": "double",
    "complex64": "single",
    "longlong": "int64",
    "ulonglong": "uint64",
    "csingle": "single",
    "cdouble": "double",
}

_zipper = (
    "zlib",
    "gzip",
    "lzma",
    "lz4",
    "zstd",
    "blosc2blosclz",
    "blosc2lz4",
    "blosc2lz4hc",
    "blosc2zlib",
    "blosc2zstd",
    "base64",
    "identity",
    "lzip",
    "lz4hc",
    "labelac",
    "slabelac",
)

_allownumpy = (
    "_ArraySize_",
    "_ArrayData_",
    "_ArrayZipSize_",
    "_ArrayZipData_",
    "_ArrayZipOffsets_",
    "_ArrayIsSparse_",
    "_ArrayIsComplex_",
)

##====================================================================================
## Python to JData encoding function
##====================================================================================


#: threads used to inflate an indexed payload when the caller asks for nothing.
#: Deliberately modest: the pipeline already runs many datasets concurrently,
#: and most of the available speedup arrives by four threads.
DEFAULT_DECODE_THREADS = min(4, os.cpu_count() or 1)


_LZ4_FRAME_MAGIC = b"\x04\x22\x4d\x18"


def _lzip_dict_size(b):
    """The dictionary size coded in an lzip header byte"""
    base = 1 << (b & 0x1F)
    return base - (base >> 4) * (b >> 5)


def _lzip_compress(raw, level=6):
    """An lzip member (as zmat and jdai write it): "LZIP", version 1, the dictionary size, a
    raw LZMA1 stream (lc 3, lp 0, pb 2, with an end marker), then the CRC32 of the data, its
    size and the member's size"""
    nbits = max(12, min(29, (max(len(raw), 1) - 1).bit_length())) if level < 9 else 25
    nbits = max(12, min(nbits, 18 + 2 * min(max(level, 0), 5)))   # (as lzip: a level's dictionary)
    dsize = 1 << nbits
    flt = [{"id": lzma.FILTER_LZMA1, "dict_size": dsize, "lc": 3, "lp": 0, "pb": 2,
            "preset": min(max(level, 0), 9)}]
    body = lzma.compress(raw, format=lzma.FORMAT_RAW, filters=flt)
    head = b"LZIP\x01" + bytes([nbits])
    total = len(head) + len(body) + 20
    return head + body + struct.pack("<IQQ", zlib.crc32(raw) & 0xFFFFFFFF, len(raw), total)


def _lzip_decompress(blob):
    """The data of one or more lzip members"""
    out = bytearray()
    at = 0
    while at + 18 <= len(blob):
        if blob[at:at + 4] != b"LZIP":
            if out:
                break                       # (trailing data after a member)
            raise ValueError("lzip: not an lzip stream")
        # version 1: CRC32, data size and member size after the stream; version 0 (zmat's
        # lzlib) leaves out the member size
        tail = 20 if blob[at + 4] >= 1 else 12
        dsize = _lzip_dict_size(blob[at + 5])
        flt = [{"id": lzma.FILTER_LZMA1, "dict_size": max(dsize, 4096), "lc": 3, "lp": 0, "pb": 2}]
        dec = lzma.LZMADecompressor(format=lzma.FORMAT_RAW, filters=flt)
        data = dec.decompress(blob[at + 6:])
        if not dec.eof:
            raise ValueError("lzip: a truncated member")
        end = len(blob) - len(dec.unused_data)
        crc, size = struct.unpack("<IQ", blob[end:end + 12])
        if size != len(data) or (zlib.crc32(data) & 0xFFFFFFFF) != crc:
            raise ValueError("lzip: a damaged member")
        out += data
        at = end + tail
    return bytes(out)


def _decompress_data(blob, codec, opt=None, offsets=None, rawsize=None):
    """Decompress a JData ``_ArrayZipData_`` payload.

    ``offsets`` is an ``_ArrayZipOffsets_`` block index.  When present and more
    than one thread is asked for, zlib and gzip payloads are inflated
    concurrently; anything unexpected about the index falls back to a serial
    inflate, since the payload is a perfectly ordinary stream either way.
    """
    opt = opt or {}
    # Decoding differs from encoding in one decisive way: inflating an indexed
    # stream in parallel yields bit-identical output, whereas *encoding*
    # block-wise produces different bytes from a single stream. So threading
    # has to stay opt-in when writing, to keep stored payloads reproducible,
    # but there is nothing to preserve when reading -- only speed to gain.
    # The parallel path is reached only by payloads that already carry an
    # index and span more than one block, so small arrays are unaffected.
    nthread = opt.get("nthread")
    if nthread is None:
        nthread = DEFAULT_DECODE_THREADS
    nthread = int(nthread or 1)
    blob = bytes(blob)

    if codec in ("zlib", "gzip"):
        if offsets and nthread > 1 and len(offsets) > 2:
            try:
                from .zlibmt import decompress_parallel

                return decompress_parallel(blob, offsets, nthread=nthread)
            except (ValueError, zlib.error):
                pass  # index unusable; the stream is still standard
        wbits = zlib.MAX_WBITS if codec == "zlib" else (zlib.MAX_WBITS | 32)
        return zlib.decompress(blob, wbits)
    if codec == "lzma":
        # an .lzma (LZMA-alone) stream, with its size or an end marker
        try:
            return lzma.decompress(blob, lzma.FORMAT_ALONE)
        except lzma.LZMAError:
            # older writers left a size the stream does not end at: read it as "unknown"
            buf = bytearray(blob)
            if len(buf) > 13:
                buf[5:13] = b"\xff\xff\xff\xff\xff\xff\xff\xff"
            return lzma.decompress(buf, lzma.FORMAT_ALONE)
    if codec == "lzip":
        return _lzip_decompress(blob)
    if codec in ("lz4", "lz4hc"):
        # (lz4hc: the same block format, written with more effort)
        # JData's lz4 is a raw LZ4 block (as zmat, jsonlab and jdai write it); LZ4 frames,
        # which older releases of this module wrote, are recognized by their magic number
        if blob[:4] == _LZ4_FRAME_MAGIC:
            import lz4.frame

            return lz4.frame.decompress(blob)
        import lz4.block

        if rawsize is None:
            # (a step inside several codecs: its size is not recorded; a buffer that grows, up
            # to LZ4's largest ratio, 255)
            size = max(64, 4 * len(blob))
            while True:
                try:
                    return lz4.block.decompress(blob, uncompressed_size=size)
                except lz4.block.LZ4BlockError:
                    if size >= 255 * len(blob) + 64:
                        raise
                    size = min(2 * size, 255 * len(blob) + 64)
        return lz4.block.decompress(blob, uncompressed_size=int(rawsize))
    if codec == "labelac":
        from .labelac import decode as _labelac_decode

        return _labelac_decode(blob)
    if codec == "slabelac":
        from .slabelac import decode as _slabelac_decode

        return _slabelac_decode(blob)
    if codec == "zstd":
        try:
            import zstandard
        except ImportError:
            raise ImportError('you must install "zstandard" to decompress zstd data')
        if rawsize is not None:
            return zstandard.ZstdDecompressor().decompress(blob, max_output_size=int(rawsize))
        return zstandard.ZstdDecompressor().decompress(blob)
    if codec.startswith("blosc2"):
        import blosc2

        return blosc2.decompress2(blob, as_bytearray=False, nthreads=nthread)
    return blob


_NOIMPORT_ZIP = frozenset(("zlib", "gzip", "base64", "identity", "labelac", "slabelac"))


def _codecs(c):
    """The compression option or _ArrayZipType_ as a list of codec names: one name, or several
    (applied from the last in the list to the first, decoded from the first to the last)"""
    if type(c) is str:
        return [c.lower()]
    if isinstance(c, np.ndarray):
        c = c.tolist()
    if isinstance(c, (list, tuple)):
        return [str(x).lower() for x in c]
    return [str(c).lower()]


def _known_codecs(c):
    """Whether every codec of a compression option is one jdata can apply"""
    if type(c) is str:
        return c.lower() in _zipper
    return all(x in _zipper for x in _codecs(c))


def _zip_type(c):
    """_ArrayZipType_ for a compression option: the name, or the list of several"""
    if type(c) is str:
        return c.lower()
    names = _codecs(c)
    return names[0] if len(names) == 1 else names


def _text_codec_last(c):
    """Whether the codec applied last (the first listed) gives text: "base64", whose text JSON
    stores as the string (no Base64 of its own)"""
    if type(c) is str:
        return c.lower() == "base64"
    return _codecs(c)[0] == "base64"


def _compress_data(rawbytes, opt, typesize=None, return_offsets=False, dims=None):
    """Compress raw bytes using the codec specified in opt['compression'].

    ``opt['nthread']`` above 1 selects a multi-threaded implementation where one
    exists.  For zlib and gzip that is :mod:`jdata.zlibmt`, whose output is an
    ordinary stream any decompressor reads, and is a pure function of the input
    (independent of the thread count) so it stays reproducible.
    """
    names = _codecs(opt["compression"])
    if len(names) > 1:
        # several codecs: applied from the last in the list to the first (a label codec, which
        # takes the shape, only as the first applied)
        if any(c in ("labelac", "slabelac") or c.startswith("blosc2") for c in names[:-1]):
            raise ValueError("labelac, slabelac and blosc2 can only be the first codec applied (the last in the list)")
        out = _compress_data(rawbytes, dict(opt, compression=names[-1]), typesize=typesize, dims=dims)
        for c in reversed(names[:-1]):
            out = _compress_data(out, dict(opt, compression=c))
        return (out, None) if return_offsets else out
    codec = names[0]
    # An explicit nthread -- even 1 -- selects the block-wise implementation, so
    # that output bytes depend only on the data and not on how many threads the
    # caller had.  Its absence keeps the historical single-stream output, so
    # existing callers see no change in the bytes they produce.
    threaded = "nthread" in opt and opt["nthread"] is not None
    nthread = int(opt.get("nthread", 1) or 1)
    # zlib's level is a real lever, not a tuning knob: on regular integer
    # recordings level 1 can be both faster *and* smaller than the default 6,
    # because levels 4+ switch to lazy matching, which on periodic data picks
    # longer matches that encode worse. Measured on a 1.17 GB CTF payload,
    # level 1 took 20.1s to level 6's 58.5s and produced 551.6 MB against
    # 563.1 MB. The default stays 6 so existing output bytes do not move.
    level = opt.get("compresslevel")
    level = 6 if level is None else int(level)
    if codec == "zlib":
        if threaded:
            # deflate independent blocks concurrently and concatenate them into
            # one ordinary zlib stream; see jdata.zlibmt.  Output is a pure
            # function of (data, level, blocksize), so it does not vary with the
            # thread count and stays reproducible.
            from .zlibmt import compress as zlibmt_compress

            return zlibmt_compress(
                rawbytes, level=level, nthread=nthread, return_offsets=return_offsets
            )
        out = zlib.compress(rawbytes, level)
        return (out, None) if return_offsets else out
    elif codec == "gzip":
        if threaded:
            from .zlibmt import gzip_compress

            return gzip_compress(
                rawbytes, level=level, nthread=nthread, return_offsets=return_offsets
            )
        gzipper = zlib.compressobj(wbits=(zlib.MAX_WBITS | 16))
        result = gzipper.compress(rawbytes)
        result += gzipper.flush()
        return (result, None) if return_offsets else result
    elif codec == "lzma":
        out = lzma.compress(rawbytes, lzma.FORMAT_ALONE)
        return (out, None) if return_offsets else out
    elif codec in ("labelac", "slabelac"):
        # label arrays: neighbour contexts along the two fastest dimensions (dims, row-major)
        if codec == "labelac":
            from .labelac import encode as _labelac_encode
        else:
            from .slabelac import encode as _labelac_encode

        es = int(typesize or 1)
        nx = int(dims[-1]) if dims else len(rawbytes) // es
        ny = int(dims[-2]) if dims and len(dims) > 1 else 1
        out = _labelac_encode(rawbytes, es, nx, ny)
        return (out, None) if return_offsets else out
    elif codec in ("lz4", "lz4hc"):
        # a raw LZ4 block (no frame, no stored size), as zmat, jsonlab and jdai write it
        import lz4.block

        mode = "high_compression" if codec == "lz4hc" else "default"
        out = lz4.block.compress(bytes(rawbytes), mode=mode, store_size=False)
        return (out, None) if return_offsets else out
    elif codec == "lzip":
        out = _lzip_compress(bytes(rawbytes), int(opt.get("compresslevel") or 6))
        return (out, None) if return_offsets else out
    elif codec == "zstd":
        try:
            import zstandard
        except ImportError:
            raise ImportError('you must install "zstandard" to compress with zstd')
        out = zstandard.ZstdCompressor(level=int(opt.get("compresslevel") or 3)).compress(bytes(rawbytes))
        return (out, None) if return_offsets else out
    elif codec.startswith("blosc2"):
        import blosc2

        BLOSC2CODEC = {
            "blosc2blosclz": blosc2.Codec.BLOSCLZ,
            "blosc2lz4": blosc2.Codec.LZ4,
            "blosc2lz4hc": blosc2.Codec.LZ4HC,
            "blosc2zlib": blosc2.Codec.ZLIB,
            "blosc2zstd": blosc2.Codec.ZSTD,
        }
        kwargs = {"nthreads": opt.get("nthread", 1)}
        if typesize:
            kwargs["typesize"] = typesize
        out = blosc2.compress2(rawbytes, codec=BLOSC2CODEC[codec], **kwargs)
        return (out, None) if return_offsets else out
    elif codec == "base64":
        # a codec like the others: its output is the Base64 text of the bytes (in JSON, the
        # payload is then Base64-encoded once more, as every payload is)
        out = base64.b64encode(bytes(rawbytes))
        return (out, None) if return_offsets else out
    # "identity": the bytes as they are (as bytes: a buffer view would be written as a list)
    out = bytes(rawbytes)
    return (out, None) if return_offsets else out


def auto_chunks(dims, elem_bytes):
    """The N-D tile shape chunks="auto" gives an array of these dimensions (_ArraySize_ order)
    and element size in bytes (both parts of a complex number): [] (one payload) for arrays of
    fewer than 2 dimensions or under 2 MiB; else tiles of about 256 KiB (arrays up to 64 MiB)
    or 1 MiB (larger ones). Dimensions shorter than an even share are taken whole and the rest
    shared out among the others, each edge a power of two (nearest by its logarithm). The same
    shapes as jdai's auto_chunks and jsonlab's jdataencode(..., 'ArrayChunks', 'auto')."""
    dims = [int(x) for x in dims]
    nd = len(dims)
    es = float(max(1, int(elem_bytes)))
    nbytes = es
    for x in dims:
        nbytes *= float(x)
    if nd < 2 or nbytes < 2.0 * 1048576:
        return []
    left = (262144.0 if nbytes <= 64.0 * 1048576 else 1048576.0) / es
    cs = [0] * nd
    nopen = nd
    edge = 1.0
    again = True
    while again and nopen > 0:
        again = False
        edge = max(left, 1.0) ** (1.0 / nopen)
        for k in range(nd):
            if cs[k] == 0 and dims[k] <= edge:
                cs[k] = max(1, dims[k])
                left /= cs[k]
                nopen -= 1
                again = True
    e = 1 << int(min(62.0, max(0.0, math.floor(math.log2(edge) + 0.5))))
    return [c if c else min(e, dims[k]) for k, c in enumerate(cs)]


def _chunk_shape(spec, d):
    """The chunk shape of a dense array d for the chunks option: None (one payload), [L] (1-D
    chunks of the flat buffer), or an N-D tile shape padded and clamped to d.shape"""
    if spec is None or spec is False:
        return None
    shape = [int(x) for x in np.shape(d)]
    if isinstance(spec, str):
        if spec.lower() != "auto":
            raise ValueError('chunks must be "auto", a number or a shape')
        return auto_chunks(shape, d.dtype.itemsize) or None
    if isinstance(spec, (int, np.integer)):
        spec = [spec]
    cs = [int(c) for c in spec]
    if not cs:
        return None
    if any(c <= 0 for c in cs):
        raise ValueError("chunks hold a zero")
    if len(cs) == 1:
        return cs
    if len(cs) > len(shape):
        raise ValueError("chunks have more dimensions than the array")
    cs = cs + shape[len(cs):]
    return [max(1, min(c, f)) for c, f in zip(cs, shape)]


def _encode_chunks(data, shape, cs, width, opt, typesize):
    """The chunks of a dense array's pre-processed buffer data (planes x numel: [real; imag]
    for complex), each shuffled and compressed on its own: 1-D chunks of the flat buffer ([L]),
    or N-D tiles of shape (row-major grid; each tile row-major, its planes one after another)"""
    planes = data.shape[0] if data.ndim > 1 else 1
    out = []
    if len(cs) == 1:
        flat = np.ascontiguousarray(data).ravel()
        tiles = (flat[p:p + cs[0]] for p in range(0, flat.size, cs[0]))
    else:
        full = np.ascontiguousarray(data).reshape([planes] + list(shape))
        count = [-(-f // c) for f, c in zip(shape, cs)]
        tiles = (
            full[(slice(None),) + tuple(slice(i * c, min((i + 1) * c, f)) for i, c, f in zip(idx, cs, shape))]
            for idx in np.ndindex(*count)
        )
    # (JSON: the Base64 of each payload, unless the codec's output is text already: "base64")
    b64 = ("base64" in opt) and opt["base64"] and not _text_codec_last(opt["compression"])
    # each tile on one thread: zlibmt's bytes do not depend on its thread count
    one = dict(opt, nthread=1) if opt.get("nthread") is not None else opt

    def pack(t):
        raw = np.ascontiguousarray(t).tobytes()
        if width > 1:
            raw = _shuffle(raw, width)
        # (labelac: the tile's own shape; a flat chunk or planes of a complex array as rows)
        tdims = list(t.shape[1:]) if (planes == 1 and len(cs) > 1) else None
        z = _compress_data(raw, one, typesize=typesize, dims=tdims)
        return base64.b64encode(z) if b64 else z

    return _tile_map(pack, list(tiles), opt.get("nthread"))


def _tile_map(fn, items, nthread):
    """fn over the chunks of an array, on nthread threads when that is more than 1 (the
    codecs release the GIL), results in order"""
    nthread = int(nthread or 1)
    if nthread <= 1 or len(items) < 2:
        return [fn(x) for x in items]
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(max_workers=min(nthread, len(items))) as pool:
        return list(pool.map(fn, items))


def _issparse(d):
    """Check if d is a scipy sparse matrix without importing scipy at module level."""
    try:
        import scipy.sparse

        return scipy.sparse.issparse(d)
    except ImportError:
        return False


def encode(d, opt=None, **kwargs):
    """
    Encode a Python data structure to portable JData-annotated dict constructs.

    Converts complex data types (numpy arrays, complex numbers, special floats)
    into JData-annotated dict/list constructs that can be serialized as JSON or
    binary JSON. Scalar types (int, float, str, bool, None) pass through unchanged.

    Args:
        d: An arbitrary Python data structure to encode. Supported types include
            float, int, str, bool, None, list, tuple, set, frozenset, dict,
            complex, numpy.ndarray, and nested combinations thereof.
        opt (dict, optional): Legacy options dict. If provided, its contents are
            merged into kwargs. Prefer passing options as keyword arguments directly.
        **kwargs: Encoding options including:
            compression (str or list): Compression codec for numpy arrays. One of 'zlib',
                'gzip', 'lzma', 'lzip', 'lz4', 'lz4hc', 'zstd', 'base64', 'identity' (no
                compression), blosc2 variants, 'labelac' (label arrays: segmentations, masks;
                experimental) or 'slabelac' (labelac for sparse labels, faster to decode); or a
                list of them, applied from the last to the first (['base64', 'zlib']: zlib, then
                Base64). Default 'zlib'.
            compressarraysize (int): Minimum array size (in elements) to trigger
                compression. Default 200.
            base64 (bool): If True, base64-encode compressed data for text JSON.
            shuffle (bool|int): byte-shuffle payloads before compressing
                (_ArrayShuffle_): True or -1 by the element size, N > 1 by N bytes.
            chunks (int|list|str): compress dense arrays in chunks (_ArrayChunks_):
                a number (1-D chunks of this many elements of the flat buffer), a
                shape (N-D tiles in _ArraySize_ order; missing trailing entries the
                full extent), or "auto" (auto_chunks(): N-D tiles of about
                256 KiB-1 MiB for arrays of 2 MiB or more, one payload for the rest).
            inplace (bool): If True, make deep copies to avoid mutating input.
            nanstring (bool): write NaN and Inf as the strings "_NaN_", "_Inf_" and "-_Inf_",
                which JSON needs (default True); saveb() sets False, as BJData stores them as
                IEEE 754 values.
            typeinfo (bool): record the class of a converted object (a torch tensor, a
                pandas DataFrame, a dataclass, ...) in "_DataInfo_" so that
                decode(..., restore=True) can rebuild it. Default True.
            table (str): how a table (pandas, polars, pyarrow, a structured array) is
                written: "columns" (default; _TableData_, a structure of arrays: typed,
                compressible, categoricals as enumerations) or "records" (_TableCols_ /
                _TableRecords_ rows, which jsonlab reads as a MATLAB table).

    Other Python objects are converted first (see jdata.jtypes): arrays of other
    libraries (anything with __array__, __dlpack__ or the buffer protocol), tables,
    labeled arrays (xarray, pandas.Series), categoricals, dataclasses, attrs classes,
    pydantic models, namedtuples, enums, dates, objects with a __jdata__() method and
    the classes added with register().

    Returns:
        The JData-annotated version of the input. Numpy arrays become dicts with
        keys like '_ArrayType_', '_ArraySize_', '_ArrayData_' (or '_ArrayZipData_'
        if compressed). Special floats become '_NaN_', '_Inf_', '-_Inf_'. Other
        types pass through or are recursively encoded.

    Examples:
        >>> import numpy as np
        >>> encode(float('nan'))
        '_NaN_'
        >>> encode(np.array([1, 2, 3], dtype=np.uint8))
        {'_ArrayType_': 'uint8', '_ArraySize_': [3], '_ArrayData_': ...}
        >>> encode({'a': [1, 2], 'b': np.zeros(3)})
        {'a': [1, 2], 'b': {'_ArrayType_': 'double', ...}}
    """
    if opt is None:
        opt = {}
    kwargs.setdefault("compression", "zlib")
    kwargs.setdefault("compressarraysize", 300)
    opt.setdefault("inplace", False)
    opt.update(kwargs)
    if not opt.get("compression"):
        opt.pop("compression", None)  # None or "": no compression

    _comp = opt.get("compression")
    if _comp is None:
        _comp = ()
    elif type(_comp) is str:            # one codec (the common case); built-in ones need no module
        _comp = () if _comp in _NOIMPORT_ZIP else (_comp.lower(),)
    else:
        _comp = _codecs(_comp)
    for _codec in _comp:
        if _codec == "lzma":
            try:
                try:
                    import lzma
                except ImportError:
                    from backports import lzma
            except ImportError:
                raise Exception(
                    "JData",
                    'you must install "lzma" module to compress with this format',
                )
        elif _codec in ("lz4", "lz4hc"):
            try:
                import lz4.block
            except ImportError:
                raise Exception(
                    "JData",
                    'you must install "lz4" module to compress with this format',
                )
        elif _codec == "zstd":
            try:
                import zstandard
            except ImportError:
                raise Exception(
                    "JData",
                    'you must install "zstandard" module to compress with this format',
                )
        elif _codec.startswith("blosc2"):
            try:
                import blosc2
            except ImportError:
                raise Exception(
                    "JData",
                    'you must install "blosc2" module to compress with this format',
                )

    t = type(d)
    if t not in _PLAIN or (t is _NDARRAY and d.dtype.kind not in "biufc"):
        low = _jtypes.lower(d, opt)
        if low is not None:
            return _encode_lowered(low, opt)

    if isinstance(d, float):
        if not opt.get("nanstring", True):
            return d  # binary JData stores NaN and Inf as IEEE 754 values
        if np.isnan(d):
            return "_NaN_"
        elif np.isinf(d):
            return "_Inf_" if (d > 0) else "-_Inf_"
        return d
    elif isinstance(d, list) or isinstance(d, set):
        return encodelist(d, **opt)
    elif isinstance(d, tuple) or isinstance(d, frozenset):
        return encodelist(list(d), **opt)
    elif isinstance(d, dict):
        return encodedict(d, **opt)
    elif isinstance(d, complex):
        newobj = {
            "_ArrayType_": "double",
            "_ArraySize_": 1,
            "_ArrayIsComplex_": True,
            "_ArrayData_": [d.real, d.imag],
        }
        return newobj
    elif _issparse(d):
        import scipy.sparse

        coo = d.tocoo()
        newobj = {}
        val_dtype = coo.data.dtype if len(coo.data) > 0 else np.float64
        if np.issubdtype(val_dtype, np.complexfloating):
            real_dtype = val_dtype.type(0).real.dtype
        else:
            real_dtype = val_dtype
        newobj["_ArrayType_"] = jdtype.get(str(real_dtype), str(real_dtype))
        newobj["_ArraySize_"] = list(d.shape)
        newobj["_ArrayIsSparse_"] = True
        if np.issubdtype(val_dtype, np.complexfloating):
            newobj["_ArrayIsComplex_"] = True
            newobj["_ArrayData_"] = [
                (coo.row + 1).astype(np.float64).tolist(),
                (coo.col + 1).astype(np.float64).tolist(),
                coo.data.real.astype(np.float64).tolist(),
                coo.data.imag.astype(np.float64).tolist(),
            ]
        else:
            newobj["_ArrayData_"] = [
                (coo.row + 1).astype(np.float64).tolist(),
                (coo.col + 1).astype(np.float64).tolist(),
                coo.data.astype(np.float64).tolist(),
            ]
        if "compression" in opt and _known_codecs(opt["compression"]):
            arraydata = np.array(newobj["_ArrayData_"])
            nrows = arraydata.shape[0]
            nnz = arraydata.shape[1] if arraydata.ndim > 1 else 0
            if nnz >= opt.get("compressarraysize", 300):
                rawbytes = arraydata.astype(np.float64).tobytes()
                newobj["_ArrayZipType_"] = _zip_type(opt["compression"])
                newobj["_ArrayZipSize_"] = [nrows, nnz]
                newobj["_ArrayZipData_"], zipoffsets = _compress_data(
                    rawbytes, opt, return_offsets=True
                )
                if zipoffsets and len(zipoffsets) > 2:
                    newobj["_ArrayZipOffsets_"] = zipoffsets
                if ("base64" in opt) and opt["base64"] and not _text_codec_last(opt["compression"]):
                    newobj["_ArrayZipData_"] = base64.b64encode(newobj["_ArrayZipData_"])
                newobj.pop("_ArrayData_")
        return newobj
    elif isinstance(d, np.ndarray) or np.iscomplex(d):
        newobj = {}
        newobj["_ArrayType_"] = jdtype[str(d.dtype)] if (str(d.dtype) in jdtype) else str(d.dtype)
        if np.isscalar(d):
            newobj["_ArraySize_"] = 1
        else:
            newobj["_ArraySize_"] = list(d.shape)
        if (
            d.dtype == np.complex64
            or d.dtype == np.complex128
            or d.dtype == np.csingle
            or d.dtype == np.cdouble
        ):
            newobj["_ArrayIsComplex_"] = True
            newobj["_ArrayData_"] = np.stack((d.ravel().real, d.ravel().imag))
        else:
            newobj["_ArrayData_"] = d.ravel()

        if "compression" in opt and d.size >= opt.get("compressarraysize", 300):
            if not _known_codecs(opt["compression"]):
                raise Exception(
                    "JData",
                    "compression method {} is not supported".format(opt["compression"]),
                )
            newobj["_ArrayZipType_"] = _zip_type(opt["compression"])
            newobj["_ArrayZipSize_"] = [1 + int("_ArrayIsComplex_" in newobj), d.size]
            # one codec dispatch, shared with the sparse path: this branch used
            # to repeat it inline and call zlib.compress directly, which meant
            # the dense array case -- the common one -- silently ignored nthread
            try:
                # ask for the block index too: DEFLATE records nothing about
                # where its blocks start, so without this a reader cannot
                # inflate them concurrently
                # shuffle (JData _ArrayShuffle_): shuffle=True or -1 by the element size,
                # a positive number by that many bytes
                raw = newobj["_ArrayData_"].data
                width = opt.get("shuffle") or 0
                if width is True or width == -1:
                    width = newobj["_ArrayData_"].dtype.itemsize
                width = int(width)
                if _codecs(opt["compression"])[-1] in ("labelac", "slabelac"):
                    width = 0  # (labels: no byte shuffle)
                cs = _chunk_shape(opt.get("chunks"), d)
                if cs:
                    # chunks (_ArrayChunks_), each shuffled and compressed on its own
                    if width > 1:
                        newobj["_ArrayShuffle_"] = width
                    newobj["_ArrayChunks_"] = cs
                    newobj["_ArrayZipData_"] = _encode_chunks(
                        newobj["_ArrayData_"], list(d.shape), cs, width, opt, d.dtype.itemsize
                    )
                    newobj.pop("_ArrayData_")
                    return newobj
                if width > 1 and newobj["_ArrayData_"].nbytes % width == 0:
                    raw = _shuffle(bytes(raw), width)
                    newobj["_ArrayShuffle_"] = width
                newobj["_ArrayZipData_"], zipoffsets = _compress_data(
                    raw,
                    opt,
                    typesize=d.dtype.itemsize,
                    return_offsets=True,
                    dims=None if "_ArrayIsComplex_" in newobj else list(d.shape),
                )
                if zipoffsets and len(zipoffsets) > 2:
                    newobj["_ArrayZipOffsets_"] = zipoffsets
            except ImportError:
                print(
                    'you must install the "%s" module to compress with this format, ignoring'
                    % opt["compression"]
                )
                newobj["_ArrayZipData_"] = newobj["_ArrayData_"].data
            if ("base64" in opt) and opt["base64"] and not _text_codec_last(opt["compression"]):
                newobj["_ArrayZipData_"] = base64.b64encode(newobj["_ArrayZipData_"])
            newobj.pop("_ArrayData_")
        return newobj
    else:
        return copy.deepcopy(d) if opt["inplace"] else d


def _encode_lowered(low, opt):
    """An object converted by jtypes.lower() -- (value, info) -- as JData: the value encoded,
    a labeled array with _ArrayLabel_/_ArrayCoords_/_ArrayUnits_, and the class recorded in
    _DataInfo_ (unless typeinfo=False)"""
    val, info = low
    if isinstance(val, _jtypes._Labeled):
        out = encode(val.values, **opt)
        if isinstance(out, dict):
            out["_ArrayLabel_"] = val.labels
            if val.coords is not None:
                out["_ArrayCoords_"] = [encode(c, **opt) for c in val.coords]
            if val.units:
                out["_ArrayUnits_"] = val.units
    else:
        if opt.get("table") == "records" and isinstance(val, dict) and "_TableData_" in val:
            val = _jtypes.records(val)
        out = encode(val, **opt)
    if info and opt.get("typeinfo", True) and isinstance(out, dict):
        out = OrderedDict(
            [("_DataInfo_", encode(info, **opt))]
            + [(k, v) for k, v in out.items() if k != "_DataInfo_"]
        )
    return out


##====================================================================================
## JData to Python decoding function
##====================================================================================


##====================================================================================
## helpers of the JData array decoder
##====================================================================================

#: JData type names (and their aliases) as numpy dtypes; logical is stored as uint8
_JD2NP = {
    "logical": "uint8",
    "char": "uint8",
    "byte": "uint8",
    "half": "float16",
    "single": "float32",
    "double": "float64",
}


def _np_dtype(name):
    return np.dtype(_JD2NP.get(str(name), str(name)))


def _flag(v):
    """A JData flag (_ArrayIsComplex_, ...): a boolean, or one in a one-element list ([true],
    as jsonlab's SingletArray writes it)"""
    if isinstance(v, (list, tuple)) and len(v) == 1:
        v = v[0]
    if isinstance(v, np.ndarray):
        return v.size > 0 and bool(v.ravel()[0])
    return bool(v)


def _dims(v):
    """_ArraySize_ / _ArrayZipSize_ / _ArrayChunks_ as a list of ints"""
    if v is None:
        return None
    if isinstance(v, (str, bytes, bytearray)):
        v = np.frombuffer(bytearray(v))
    return [int(x) for x in np.asarray(v).ravel().tolist()]


_SPECIAL = {"_NaN_": float("nan"), "_Inf_": float("inf"), "+_Inf_": float("inf"), "-_Inf_": float("-inf")}


def _specials(x):
    """A list of numbers with JData's "_NaN_", "_Inf_" and "-_Inf_" strings as the numbers (as
    jsonlab and jdai write non-finite values inside _ArrayData_)"""
    if isinstance(x, list):
        return [_specials(v) for v in x]
    if isinstance(x, str):
        return _SPECIAL.get(x, x)
    return x


def _payload(z, opt, zipt):
    """A compressed payload as bytes: base64 text (JSON), bytes, or a uint8 array (BJData)"""
    if isinstance(z, str):
        z = z.encode("ascii")
    # (JSON: the Base64 of the payload, unless the codec's output is text: "base64" decodes it)
    if ("base64" in opt) and opt["base64"] and zipt != "base64":
        if isinstance(z, (bytes, bytearray)):
            z = base64.b64decode(z)
    if isinstance(z, np.ndarray):
        z = z.tobytes()
    elif isinstance(z, list):
        z = bytes(bytearray(int(v) & 0xFF for v in z))
    return bytes(z)


def _unshuffle(raw, width):
    """Bytes shuffled by _ArrayShuffle_ (width bytes per element) back in element order"""
    if width <= 1 or len(raw) % width:
        return raw
    return np.frombuffer(raw, np.uint8).reshape(width, -1).T.tobytes()


def _shuffle(raw, width):
    if width <= 1 or len(raw) % width:
        return raw
    return np.frombuffer(bytes(raw), np.uint8).reshape(-1, width).T.tobytes()


def _shuffle_width(d):
    v = d.get("_ArrayShuffle_")
    if v is None:
        return 0
    v = int(np.asarray(v).ravel()[0])
    if v < 0:
        raise ValueError("bit-wise shuffled payloads (_ArrayShuffle_ < 0) are not supported")
    return v


def _inflate(z, d, opt, nbytes):
    """One compressed payload (or chunk) of d, nbytes long once decompressed, unshuffled"""
    zipt = d.get("_ArrayZipType_", "base64")
    names = [zipt.lower()] if type(zipt) is str else _codecs(zipt)
    for c in names:
        if c not in _zipper:
            raise Exception("JData", "compression method {} is not supported".format(c))
    if len(names) > 1:
        # several codecs: decoded from the first (the last applied) to the last; in JSON, a list
        # starting with base64 has that codec's text as the string (no Base64 of JSON's own)
        raw = _payload(z, opt, names[0])
        for k, c in enumerate(names):
            if c == "base64":
                raw = base64.b64decode(bytes(raw))
            elif c != "identity":
                raw = _decompress_data(raw, c, opt, None, rawsize=nbytes if k == len(names) - 1 else None)
        return _unshuffle(bytes(raw), _shuffle_width(d))
    zipt = names[0]
    raw = _payload(z, opt, zipt)
    if zipt == "base64":
        # the codec's Base64 text; one Base64-encoded a second time (earlier jdai) decodes to
        # text again, not to the array's size
        raw = base64.b64decode(bytes(raw))
        if nbytes is not None and len(raw) != nbytes:
            try:
                again = base64.b64decode(bytes(raw), validate=True)
            except Exception:
                again = None
            if again is not None and len(again) == nbytes:
                raw = again
    elif zipt != "identity":
        raw = _decompress_data(raw, zipt, opt, d.get("_ArrayZipOffsets_"), rawsize=nbytes)
    return _unshuffle(bytes(raw), _shuffle_width(d))


def _chunk_into(el, d, opt, dtype, n, planes, fill):
    """One chunk element as n elements per plane (planes after one another): a compressed
    payload, or a special chunk (JData chunk extension): a number (that value everywhere,
    imaginary parts 0), null (_ArrayFillValue_, else 0), or the tile's elements uncompressed
    (a typed array other than uint8, or a list of numbers in JSON)"""
    es = dtype.itemsize
    if el is None or isinstance(el, (bool, int, float, np.number)):
        v = 0 if el is None and fill is None else (fill if el is None else el)
        out = np.zeros(n * planes, dtype)
        out[:n] = v
        return out
    if isinstance(el, np.ndarray) and el.dtype != np.uint8:
        return el.astype(dtype).ravel()
    if isinstance(el, list) and el and not isinstance(el[0], (str, bytes)) and len(el) == n * planes:
        return np.asarray(_specials(el), dtype=dtype)
    return np.frombuffer(_inflate(el, d, opt, n * planes * es), dtype=dtype)


def _tiles_into(out_planes, chunks, cs, full, d, opt, dtype, planes, fill):
    """Assemble N-D tiles (cs: the tile shape, full: the array's shape, in storage order) into
    out_planes (planes x full, row-major); tiles in row-major order of the tile grid"""
    count = [-(-f // c) if f else 0 for f, c in zip(full, cs)]
    ntiles = int(np.prod(count)) if count else 1
    if len(chunks) != ntiles:
        raise ValueError("the number of chunks does not match _ArrayChunks_")
    def unpack(t):
        idx = np.unravel_index(t, count) if count else ()
        sl = tuple(slice(i * c, min((i + 1) * c, f)) for i, c, f in zip(idx, cs, full))
        ext = [s_.stop - s_.start for s_ in sl]
        n = int(np.prod(ext)) if ext else 1
        tile = _chunk_into(chunks[t], d, opt, dtype, n, planes, fill).reshape([planes] + ext)
        for p in range(planes):
            out_planes[p][sl] = tile[p]     # tiles do not overlap: safe from several threads

    nthread = opt.get("nthread")
    _tile_map(unpack, list(range(ntiles)), DEFAULT_DECODE_THREADS if nthread is None else nthread)


def _preprocessed(d, opt, dtype, zipsize, size, dense, planes):
    """The pre-processed array of d (its _ArrayZipSize_ shape, as a flat array of dtype): one
    compressed payload, or chunks (_ArrayChunks_): flat segments ([L]), N-D tiles of a dense
    array's own dimensions (_ArraySize_ order), or N-D tiles of _ArrayZipSize_"""
    z = d["_ArrayZipData_"]
    total = int(np.prod(zipsize))
    es = dtype.itemsize
    fill = d.get("_ArrayFillValue_")
    if "_ArrayChunks_" in d and isinstance(z, list):
        cs = _dims(d["_ArrayChunks_"])
        out = np.zeros(total, dtype)
        if len(cs) == 1:
            pos = 0
            for el in z:
                n = min(cs[0], total - pos)
                out[pos:pos + n] = _chunk_into(el, d, opt, dtype, n, 1, fill)[:n]
                pos += n
            if pos != total:
                raise ValueError("the chunks do not add up to _ArrayZipSize_")
        elif dense:
            colmajor = str(d.get("_ArrayOrder_", "r")).lower()[:1] in ("c", "f")
            full = list(size)
            cs = cs + full[len(cs):]
            cs = [max(1, min(c, f)) for c, f in zip(cs, full)]
            if colmajor:
                full, cs = full[::-1], cs[::-1]
            numel = int(np.prod(full)) if full else 1
            planes_view = [out[p * numel:(p + 1) * numel].reshape(full) for p in range(planes)]
            _tiles_into(planes_view, z, cs, full, d, opt, dtype, planes, fill)
        else:
            cs = [max(1, min(c, f)) for c, f in zip(cs, zipsize)]
            _tiles_into([out.reshape(zipsize)], z, cs, list(zipsize), d, opt, dtype, 1, fill)
        pre = out
    else:
        pre = np.frombuffer(_inflate(z, d, opt, total * es), dtype=dtype)
    if str(d.get("_ArrayZipEndian_", "little")).lower() == "big" and es > 1:
        pre = pre.byteswap()
    return pre


def _shape_args(shape):
    """_ArrayShape_ as (name, [params]): "upper", or ["band", 2, 1]"""
    if isinstance(shape, (list, tuple)):
        if not shape:
            return "", []
        return str(shape[0]).lower(), [int(v) for v in shape[1:]]
    return str(shape).lower(), []


def _band_matrix(rows, m, n, kd, dtype):
    """A band matrix from its storage (LAPACK's, as the specification has it): one row per
    diagonal, row r holding diagonal kd[r] (column - row), each element in its own column"""
    a = np.zeros((m, n), dtype)
    w = rows.shape[1]
    for r, k in enumerate(kd):
        j = np.arange(max(0, k), min(n, m + k, w))
        a[j - k, j] = rows[r, j]
    return a


def _unshape_plane(name, params, data, m, n, dtype, herm):
    """One real plane of a shaped 2-D matrix (_ArrayShape_), m x n, from its pre-processed data"""
    flat = np.asarray(data).ravel()
    conj = np.conj if herm else (lambda x: x)
    if name == "zero":
        return np.zeros((m, n), dtype)
    if name == "identity":
        return (flat[0] if flat.size else 1) * np.eye(m, n, dtype=dtype)
    if name == "diag":
        a = np.zeros((m, n), dtype)
        k = min(m, n, flat.size)
        a[np.arange(k), np.arange(k)] = flat[:k]
        return a
    if name in ("upper", "uppersymm", "upperherm", "lower", "lowersymm", "lowerherm"):
        # the entries of the triangle, in row-major order (a non-square matrix too)
        mask = np.triu(np.ones((m, n), bool)) if name.startswith("upper") else np.tril(np.ones((m, n), bool))
        a = np.zeros((m, n), dtype)
        a[mask] = flat[: int(mask.sum())]
        if name.endswith(("symm", "herm")):
            off = np.triu(a, 1) if name.startswith("upper") else np.tril(a, -1)
            a = a + conj(off).T
        return a
    if name.endswith("band"):
        if name == "band":
            up = params[0] if params else None
            lo = params[1] if len(params) > 1 else up
            nrows = None if up is None else up + lo + 1
        else:
            nrows = params[0] + 1 if params else None
        rows = np.asarray(data)
        if rows.ndim != 2 or (nrows is not None and rows.shape[0] != nrows):
            rows = flat.reshape(nrows if nrows else 1, -1)
        nrows = rows.shape[0]
        if name == "band":
            if up is None:
                up = lo = (nrows - 1) // 2
            kd = list(range(up, -lo - 1, -1))
        elif name.startswith("upper"):
            kd = list(range(nrows - 1, -1, -1))
        else:
            kd = list(range(0, -nrows, -1))
        a = _band_matrix(rows, m, n, kd, dtype)
        if name in ("uppersymmband", "upperhermband"):
            a = a + conj(np.triu(a, 1)).T
        elif name in ("lowersymmband", "lowerhermband"):
            a = a + conj(np.tril(a, -1)).T
        return a
    if name == "toeplitz":
        # the first row, then the first column (padded at the rear)
        rows = np.asarray(data).reshape(2, -1)
        r, c = rows[0], rows[1]
        a = np.zeros((m, n), dtype)
        for i in range(m):
            for j in range(n):
                k = j - i
                if k >= 0 and k < r.size:
                    a[i, j] = r[k]
                elif k < 0 and -k < c.size:
                    a[i, j] = c[-k]
        return a
    if name == "circulant":
        c = flat[:n]
        idx = (np.arange(n)[None, :] - np.arange(m)[:, None]) % n
        return c[idx].astype(dtype)
    if name == "hankel":
        # the first row, then the last column; the two share the corner element
        rows = np.asarray(data).reshape(2, -1)
        h = np.concatenate([rows[0][:n], rows[1][1:m]])
        idx = np.arange(m)[:, None] + np.arange(n)[None, :]
        return h[idx].astype(dtype)
    raise ValueError("_ArrayShape_ {} is not supported".format(name))


def _unshape(d, pre, size, dtype, cpx):
    """A shaped annotated matrix (_ArrayShape_ other than "range") as a dense numpy array"""
    name, params = _shape_args(d["_ArrayShape_"])
    if len(size) != 2:
        raise ValueError("_ArrayShape_ {} needs a 2-D _ArraySize_".format(name))
    m, n = int(size[0]), int(size[1])
    if cpx:
        planes = np.asarray(pre)
        if planes.ndim < 2 or planes.shape[0] != 2:
            planes = planes.reshape(2, -1)  # (the real parts, then the imaginary parts)
        herm = "herm" in name
        re = _unshape_plane(name.replace("herm", "symm"), params, planes[0], m, n, dtype, False)
        im = _unshape_plane(name.replace("herm", "symm"), params, planes[1], m, n, dtype, False)
        if herm:
            # (the mirrored imaginary parts change sign)
            if name.startswith("upper"):
                im = np.triu(im) - np.triu(im, 1).T
            else:
                im = np.tril(im) - np.tril(im, -1).T
        return re + 1j * im
    return _unshape_plane(name, params, pre, m, n, dtype, False)


def _decode_dense(d, opt):
    """A dense annotated array (_ArrayData_ or _ArrayZipData_) as a numpy array (or a scalar
    when _ArraySize_ is the number 1)"""
    jdt = str(d["_ArrayType_"])
    dtype = _np_dtype(jdt)
    asize = d.get("_ArraySize_")
    shapename = _shape_args(d["_ArrayShape_"])[0] if "_ArrayShape_" in d else ""
    if d.get("_ArrayShape_") == "range" and "_ArrayData_" in d and len(_dims(asize) or []) == 1:
        # a 1-D range: [start, end], both included
        ends = np.asarray(_specials(d["_ArrayData_"]), dtype=np.float64).ravel()
        vals = np.linspace(ends[0], ends[-1], _dims(asize)[0])
        return (np.rint(vals) if dtype.kind in "iub" else vals).astype(dtype)
    scalar = not isinstance(asize, (list, tuple, np.ndarray, str, bytes)) and asize == 1
    size = _dims(asize) if asize is not None else None
    cpx = "_ArrayIsComplex_" in d and _flag(d["_ArrayIsComplex_"])
    if "_ArrayZipData_" in d:
        numel = int(np.prod(size)) if size else 1
        zipsize = _dims(d.get("_ArrayZipSize_")) or ([2, numel] if cpx else [1, numel])
        pre = _preprocessed(d, opt, dtype, zipsize, size or [numel], True, 2 if cpx else 1).reshape(zipsize)
    elif "_ArrayData_" in d:
        data = d["_ArrayData_"]
        if isinstance(data, str):
            pre = np.frombuffer(data, dtype=dtype)
        else:
            pre = np.asarray(_specials(data) if isinstance(data, list) else data, dtype=dtype)
        if "_ArrayZipSize_" in d:
            zs = _dims(d["_ArrayZipSize_"])
            if int(np.prod(zs)) == pre.size:
                pre = pre.reshape(zs)
    elif shapename == "zero":
        pre = None                          # (a "zero" shape needs only _ArraySize_)
    else:
        raise Exception("JData", "one and only one of _ArrayData_ or _ArrayZipData_ is required")
    if shapename and shapename != "range":
        newobj = _unshape(d, pre, size, dtype, cpx)
        if jdt == "logical":
            newobj = newobj.astype(np.bool_)
        return newobj
    newobj = pre
    if cpx:
        pre = pre.reshape(2, -1)
        newobj = pre[0] + 1j * pre[1]
    if size is None:
        size = list(newobj.shape)
    order = str(d.get("_ArrayOrder_", "r")).lower()
    newobj = newobj.reshape(size, order="F" if order in ("c", "col", "column", "f") else "C")
    fill = d.get("_ArrayFillValue_")
    if fill is not None and newobj.dtype.kind == "f":
        # entries equal to the fill value are missing (as NaN, as jsonlab reads them)
        newobj = np.where(newobj == np.asarray(fill, dtype=newobj.dtype), np.nan, newobj)
    if jdt == "logical":
        newobj = newobj.astype(np.bool_)
    if scalar:
        return newobj.item()
    return newobj


def _decode_enum(d, opt):
    """A JData enumeration (_EnumKey_ / _EnumValue_) as the list of values it encodes: the key
    of each 1-based code, None for 0 (a missing value), nested as the codes are when N-D"""
    keys = decode(d["_EnumKey_"], **opt)
    if isinstance(keys, np.ndarray):
        keys = keys.tolist()
    elif not isinstance(keys, list):
        keys = [keys]
    codes = decode(d["_EnumValue_"], **opt)
    codes = np.asarray(codes)
    table = [None] + list(keys)
    flat = [table[int(c)] for c in codes.ravel().tolist()]
    if codes.ndim <= 1:
        return flat
    return np.array(flat, dtype=object).reshape(codes.shape).tolist()


def decode(d, opt=None, **kwargs):
    """
    Decode JData-annotated dict constructs back into native Python data.

    Reverses the encoding performed by encode(). Recognizes JData annotation keys
    ('_ArrayType_', '_ArraySize_', '_ArrayData_', '_ArrayZipData_', etc.) and
    reconstructs numpy arrays, complex numbers, and special float values.

    Args:
        d: A JData-annotated Python data structure (dict, list, or scalar).
        opt (dict, optional): Legacy options dict merged into kwargs.
        **kwargs: Decoding options including:
            base64 (bool): If True, expect base64-encoded compressed data.
            inplace (bool): If True, make deep copies to avoid mutating input.
            maxlinklevel (int): Maximum depth for resolving '_DataLink_' references.
            restore (bool): If True, rebuild the objects whose class encode() recorded in
                "_DataInfo_" (torch tensors, pandas/polars/pyarrow tables, xarray arrays,
                PIL images, ... and the classes added with jtypes.register()); a labeled
                array becomes an xarray.DataArray and a table a pandas.DataFrame when those
                import. Default False: numpy arrays, dicts and lists.

    Returns:
        The decoded native Python data structure with numpy arrays, complex numbers,
        and special floats restored. A table (_TableData_ or _TableRecords_) is a dict of
        its columns.

    Examples:
        >>> decode('_NaN_')
        nan
        >>> decode({'_ArrayType_': 'uint8', '_ArraySize_': [3], '_ArrayData_': [1, 2, 3]})
        array([1, 2, 3], dtype=uint8)
    """

    if opt is None:
        opt = {}
    from .jfile import jdlink

    opt.setdefault("inplace", False)
    opt.setdefault("maxlinklevel", 0)
    opt.update(kwargs)

    if (isinstance(d, str) or type(d) == "unicode") and len(d) <= 6 and len(d) > 4 and d[-1] == "_":
        if d == "_NaN_":
            return float("nan")
        elif d == "_Inf_":
            return float("inf")
        elif d == "-_Inf_":
            return float("-inf")
        elif d == "+_Inf_":
            return float("inf")
        return d
    elif isinstance(d, list) or isinstance(d, set):
        return decodelist(d, **opt)
    elif isinstance(d, tuple) or isinstance(d, frozenset):
        return decodelist(list(d), **opt)
    elif isinstance(d, dict):
        out = _decode_dict(d, opt)
        if opt.get("restore") and (
            "_DataInfo_" in d or isinstance(out, (_jtypes._LabeledValue, _jtypes._TableValue))
        ):
            return _jtypes.restore(out, d, opt)
        return _jtypes._plain(out)
    else:
        return copy.deepcopy(d) if opt["inplace"] else d


def _decode_dict(d, opt):
    """decode() of a dict"""
    from .jfile import jdlink

    if "_ArrayType_" in d:
        # Early intercept for sparse arrays
        if "_ArrayIsSparse_" in d and _flag(d["_ArrayIsSparse_"]):
            try:
                import scipy.sparse
            except ImportError:
                raise ImportError('To decode sparse JData, install scipy: "pip install scipy"')
            shape = (
                tuple(d["_ArraySize_"])
                if isinstance(d["_ArraySize_"], list)
                else (d["_ArraySize_"],)
            )
            is_complex = "_ArrayIsComplex_" in d and _flag(d["_ArrayIsComplex_"])
            if "_ArrayZipData_" in d:
                zipsize = _dims(d["_ArrayZipSize_"])
                arraydata = (
                    _preprocessed(d, opt, _np_dtype(d["_ArrayType_"]), zipsize, None, False, 1)
                    .reshape(zipsize)
                    .astype(np.float64)
                )
            else:
                arraydata = np.array(_specials(d["_ArrayData_"]), dtype=np.float64)
            if arraydata.ndim == 1:
                nrows = 4 if is_complex else 3
                nnz = len(arraydata) // nrows
                arraydata = arraydata.reshape(nrows, nnz)
            rows = arraydata[0].astype(np.intp) - 1
            cols = arraydata[1].astype(np.intp) - 1
            if is_complex:
                vals = arraydata[2] + 1j * arraydata[3]
            else:
                vals = arraydata[2]
            return scipy.sparse.csc_matrix((vals, (rows, cols)), shape=shape)

        out = _decode_dense(d, opt)
        if "_ArrayLabel_" in d and opt.get("restore"):
            coords = d.get("_ArrayCoords_")
            units = d.get("_ArrayUnits_")
            out = _jtypes._LabeledValue(
                values=out,
                labels=[str(x) for x in decode(d["_ArrayLabel_"], **opt)],
                coords=[decode(c, **opt) for c in coords] if coords is not None else None,
                units=[units] * np.ndim(out) if isinstance(units, str) else units,
            )
        return out
    elif "_MapData_" in d:
        return _decode_map(d, opt)
    elif "_ByteStream_" in d:
        return _decode_bytestream(d["_ByteStream_"], opt)
    elif "_TableData_" in d or "_TableRecords_" in d:
        return _decode_table(d, opt)
    elif "_EnumKey_" in d and "_EnumValue_" in d and opt.get("enum", True):
        return _decode_enum(d, opt)
    elif "_DataLink_" in d:
        if opt["maxlinklevel"] > 0 and "_DataLink_" in d:
            if isinstance(d["_DataLink_"], str):
                datalink = d["_DataLink_"]
                if re.search("\:\$", datalink):
                    ref = re.search(
                        "^(?P<proto>[a-zA-Z]+://)*(?P<path>.+)(?P<delim>\:)()*(?P<jsonpath>(?<=:)\$\d*\.*.*)*",
                        datalink,
                    )
                else:
                    ref = re.search(
                        "^(?P<proto>[a-zA-Z]+://)*(?P<path>.+)(?P<delim>\:)*(?P<jsonpath>(?<=:)\$\d*\..*)*",
                        datalink,
                    )
                if ref and ref.group("path"):
                    uripath = ref.group("proto") + ref.group("path")
                    newobj, fname = jdlink(uripath)
                    if os.path.exists(fname):
                        opt["maxlinklevel"] = opt["maxlinklevel"] - 1
                        if ref.group("jsonpath"):
                            newobj = jsonpath(newobj, ref.group("jsonpath"))
                    return newobj
                else:
                    raise Exception(
                        "JData",
                        "_DataLink_ contains invalid URL",
                    )
    return decodedict(d, **opt)


def _hashable(k):
    """A decoded _MapData_ key as a dict key: lists and arrays as tuples, numpy scalars as numbers"""
    if isinstance(k, np.ndarray):
        return tuple(_hashable(x) for x in k.tolist()) if k.ndim else k.item()
    if isinstance(k, list):
        return tuple(_hashable(x) for x in k)
    if isinstance(k, np.generic):
        return k.item()
    if isinstance(k, float) and k.is_integer():
        return int(k)
    return k


def _decode_map(d, opt):
    """_MapData_ ([[key, value], ...], keys of any type) as a dict"""
    pairs = d["_MapData_"]
    if pairs is None:
        return {}
    if isinstance(pairs, np.ndarray):
        pairs = pairs.tolist()
    out = OrderedDict()
    for p in pairs:
        if isinstance(p, np.ndarray):
            p = p.tolist()
        if not isinstance(p, (list, tuple)) or len(p) != 2:
            raise ValueError("_MapData_ must be a list of [key, value] pairs")
        out[_hashable(decode(p[0], **opt))] = decode(p[1], **opt)
    return dict(out)


def _decode_bytestream(z, opt):
    """_ByteStream_ as bytes: Base64 text (JSON); a byte array ([$B, or [$U), or the bytes of an
    H value (earlier JData drafts) in BJData"""
    if isinstance(z, str):
        return base64.b64decode(z)
    if isinstance(z, (bytes, bytearray)):
        return bytes(z)
    if isinstance(z, np.ndarray):
        return z.astype(np.uint8).tobytes()
    if isinstance(z, (list, tuple)):
        return bytes(bytearray(int(v) & 0xFF for v in z))
    return z


def _decode_table(d, opt):
    """A table -- structure of arrays (_TableData_) or rows (_TableCols_/_TableRecords_) --
    as a dict of its columns"""
    if "_TableData_" in d:
        cols = decode(d["_TableData_"], **opt)
        if not isinstance(cols, dict):  # an array of structures
            recs = cols if isinstance(cols, list) else [cols]
            names = []
            for r in recs:
                names += [k for k in r if k not in names]
            cols = OrderedDict((n, [r.get(n) for r in recs]) for n in names)
        return _jtypes._TableValue((k, _as_column(v)) for k, v in cols.items())
    recs = decode(d["_TableRecords_"], **opt)
    names = d.get("_TableCols_") or []
    if isinstance(names, str):
        names = [names]
    names = [n.get("DataName", "") if isinstance(n, dict) else str(n) for n in names]
    if isinstance(recs, np.ndarray) and recs.dtype.names:
        columns = [recs[n] for n in recs.dtype.names]
        names = names or list(recs.dtype.names)
    elif isinstance(recs, np.ndarray):
        recs = recs.reshape(recs.shape[0], -1) if recs.ndim else recs.reshape(1, 1)
        columns = [recs[:, j] for j in range(recs.shape[1])]
    else:
        recs = recs if isinstance(recs, list) else [recs]
        recs = [list(r) if isinstance(r, (list, np.ndarray)) else [r] for r in recs]
        width = max([len(r) for r in recs] or [0])
        columns = [[r[j] if j < len(r) else None for r in recs] for j in range(width)]
    names = [
        names[j] if j < len(names) and names[j] else "Var%d" % (j + 1) for j in range(len(columns))
    ]
    return _jtypes._TableValue((n, _as_column(c)) for n, c in zip(names, columns))


def _as_column(c):
    """A decoded column: a list of numbers (or of booleans) as a numpy array"""
    if isinstance(c, list) and c and all(isinstance(v, (bool, np.bool_)) for v in c):
        return np.asarray(c, dtype=bool)
    if (
        isinstance(c, list)
        and c
        and all(
            isinstance(v, (int, float, np.number)) and not isinstance(v, (bool, np.bool_))
            for v in c
        )
    ):
        return np.asarray(c)
    return c


##====================================================================================
## helper functions
##====================================================================================


def _specials_out(x):
    if isinstance(x, list):
        return [_specials_out(v) for v in x]
    if isinstance(x, float) and not np.isfinite(x):
        return "_NaN_" if np.isnan(x) else ("_Inf_" if x > 0 else "-_Inf_")
    return x


def jsonfilter(obj):
    """
    JSON serialization fallback handler for non-serializable Python types.

    Intended for use as the 'default' parameter of json.dumps(). Converts numpy
    types, bytes, and special floats to JSON-compatible representations.

    Args:
        obj: A Python object that is not natively JSON-serializable.

    Returns:
        A JSON-serializable equivalent: numpy arrays become lists, numpy scalars
        become Python scalars, bytes become UTF-8 strings, NaN/Inf become JData
        string annotations. Returns None if the type is not handled.
    """
    if type(obj) == "long":
        return str(obj)
    elif type(obj).__module__ == np.__name__:
        if isinstance(obj, np.ndarray):
            if obj.dtype.kind in "fc" and not np.all(np.isfinite(obj)):
                # JSON has no NaN or Inf: JData's "_NaN_", "_Inf_" and "-_Inf_" strings (as
                # jsonlab and jdai write them inside _ArrayData_)
                return _specials_out(obj.tolist())
            return obj.tolist()
        else:
            v = obj.item()
            if isinstance(v, float) and not np.isfinite(v):
                return "_NaN_" if np.isnan(v) else ("_Inf_" if v > 0 else "-_Inf_")
            return v
    elif isinstance(obj, (bytes, bytearray)):
        return obj.decode("utf-8")
    elif isinstance(obj, float):
        if np.isnan(obj):
            return "_NaN_"
        elif np.isinf(obj):
            return "_Inf_" if (obj > 0) else "-_Inf_"


# -------------------------------------------------------------------------------------


def encodedict(d0, **kwargs):
    """
    Encode all values in a dict using JData annotations.

    Iterates over key-value pairs and recursively calls encode() on each.
    Keys that are themselves non-string types are also encoded.

    Args:
        d0 (dict): The input dictionary to encode.
        **kwargs: Options passed through to encode() for each value.

    Returns:
        dict: A new dictionary with all values JData-encoded.
    """
    d = dict(d0)
    for k, v in d0.items():
        if isinstance(v, np.ndarray) and isinstance(k, str) and (k in _allownumpy):
            continue
        newkey = encode(k, **kwargs)
        d[newkey] = encode(v, **kwargs)
        if k != newkey:
            d.pop(k)
    return d


# -------------------------------------------------------------------------------------


def encodelist(d0, **kwargs):
    """
    Encode all elements in a list using JData annotations.

    Iterates over list elements and recursively calls encode() on each.

    Args:
        d0 (list): The input list to encode.
        **kwargs: Options passed through to encode() for each element.
            inplace (bool): If True, deep-copy elements before encoding.

    Returns:
        list: A new list with all elements JData-encoded.
    """
    if kwargs.get("inplace", False):
        d = [copy.deepcopy(x) if not isinstance(x, np.ndarray) else x for x in d0]
    else:
        d = list(d0)
    for i, s in enumerate(d):
        d[i] = encode(s, **kwargs)
    return d


# -------------------------------------------------------------------------------------


def decodedict(d0, **kwargs):
    """
    Decode all values in a JData-annotated dict back to native types.

    Iterates over key-value pairs and recursively calls decode() on each value.

    Args:
        d0 (dict): The input JData-annotated dictionary.
        **kwargs: Options passed through to decode() for each value.

    Returns:
        dict: A new dictionary with all values decoded to native Python types.
    """
    d = dict(d0)
    for k, v in d0.items():
        newkey = encode(k, **kwargs)
        d[newkey] = decode(v, **kwargs)
        if k != newkey:
            d.pop(k)
    return d


# -------------------------------------------------------------------------------------


def decodelist(d0, **kwargs):
    """
    Decode all elements in a JData-annotated list back to native types.

    Iterates over list elements and recursively calls decode() on each.

    Args:
        d0 (list): The input JData-annotated list.
        **kwargs: Options passed through to decode() for each element.
            inplace (bool): If True, deep-copy elements before decoding.

    Returns:
        list: A new list with all elements decoded to native Python types.
    """
    if kwargs.get("inplace", False):
        d = [copy.deepcopy(x) if not isinstance(x, np.ndarray) else x for x in d0]
    else:
        d = list(d0)
    for i, s in enumerate(d):
        d[i] = decode(s, **kwargs)
    return d


# -------------------------------------------------------------------------------------


def zlibencode(buf):
    """
    Compress a bytes buffer using zlib.

    Args:
        buf (bytes): Raw byte data to compress.

    Returns:
        bytes: Zlib-compressed data.
    """
    return zlib.compress(buf)


# -------------------------------------------------------------------------------------


def gzipencode(buf):
    """
    Compress a bytes buffer using gzip format.

    Args:
        buf (bytes): Raw byte data to compress.

    Returns:
        bytes: Gzip-compressed data.
    """
    gzipper = zlib.compressobj(wbits=(zlib.MAX_WBITS | 16))
    newbuf = gzipper.compress(buf)
    newbuf += gzipper.flush()
    return newbuf


# -------------------------------------------------------------------------------------


def lzmaencode(buf):
    """
    Compress a bytes buffer using LZMA (FORMAT_ALONE).

    Args:
        buf (bytes): Raw byte data to compress.

    Returns:
        bytes: LZMA-compressed data.
    """
    return lzma.compress(buf, lzma.FORMAT_ALONE)


# -------------------------------------------------------------------------------------


def lz4encode(buf):
    """
    Compress a bytes buffer using LZ4 frame format.

    Requires the 'lz4' package to be installed.

    Args:
        buf (bytes): Raw byte data to compress.

    Returns:
        bytes: LZ4-compressed data.

    Raises:
        ImportError: If the lz4 module is not installed.
    """
    try:
        import lz4.frame
    except ImportError:
        raise Exception(
            "JData",
            'you must install "lz4" module to compress with this format',
        )
    return lz4.frame.compress(bytes(buf))


# -------------------------------------------------------------------------------------


def base64encode(buf):
    """
    Encode a bytes buffer to base64.

    Args:
        buf (bytes): Raw byte data to encode.

    Returns:
        bytes: Base64-encoded data.
    """
    return base64.b64encode(buf)


# -------------------------------------------------------------------------------------


def zlibdecode(buf):
    """
    Decompress a zlib-compressed bytes buffer.

    Args:
        buf (bytes): Zlib-compressed byte data.

    Returns:
        bytes: Decompressed raw data.
    """
    return zlib.decompress(buf)


# -------------------------------------------------------------------------------------


def gzipdecode(buf):
    """
    Decompress a gzip-compressed bytes buffer.

    Args:
        buf (bytes): Gzip-compressed byte data.

    Returns:
        bytes: Decompressed raw data.
    """
    return zlib.decompress(bytes(buf), zlib.MAX_WBITS | 32)


# -------------------------------------------------------------------------------------


def lzmadecode(buf):
    """
    Decompress an LZMA-compressed bytes buffer.

    Args:
        buf (bytes): LZMA-compressed byte data.

    Returns:
        bytes: Decompressed raw data.
    """
    newbuf = bytearray(buf)  # set length to -1 (unknown) if EOF appears
    newbuf[5:13] = b"\xff\xff\xff\xff\xff\xff\xff\xff"
    return lzma.decompress(newbuf, lzma.FORMAT_ALONE)


# -------------------------------------------------------------------------------------


def lz4decode(buf):
    """
    Decompress an LZ4-compressed bytes buffer.

    Requires the 'lz4' package to be installed.

    Args:
        buf (bytes): LZ4-compressed byte data.

    Returns:
        bytes: Decompressed raw data.

    Raises:
        ImportError: If the lz4 module is not installed.
    """
    try:
        import lz4.frame
    except ImportError:
        raise Exception(
            "JData",
            'you must install "lz4" module to compress with this format',
        )
    return lz4.frame.decompress(bytes(buf))


# -------------------------------------------------------------------------------------


def base64decode(buf):
    """
    Decode a base64-encoded bytes buffer.

    Args:
        buf (bytes): Base64-encoded byte data.

    Returns:
        bytes: Decoded raw data.
    """
    return base64.b64decode(buf)


# -------------------------------------------------------------------------------------


def jdataencode(obj, **kwargs):
    return encode(obj, **kwargs)


# -------------------------------------------------------------------------------------


def jdatadecode(obj, **kwargs):
    return decode(obj, **kwargs)


# -------------------------------------------------------------------------------------

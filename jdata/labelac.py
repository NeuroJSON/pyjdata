"""labelac (experimental): a lossless codec for label arrays (segmentations, parcellations, masks)

Every element is predicted from its left, up and front neighbours (the elements before it along the
three fastest-varying dimensions of the row-major array). Their labels pick a context with adaptive
counts, and an rANS coder codes the element with them: inside a region all three neighbours agree
and an element costs a small fraction of a bit. Elements are coded in wavefront planes
(x + y + z constant), each plane with the counts from the planes before it, so a whole plane is
decoded at once: this module is vectorized with numpy (a loop over planes and over groups of rANS
lanes, not over elements). The format is jdai's (src/labelac.cpp), byte for byte.

    stream = labelac.encode(data, es, nx, ny)    # bytes of es-byte elements, two fastest dims
    data = labelac.decode(stream)                # the bytes back
    z = labelac.compress(a)                      # an integer numpy array (its shape gives nx, ny)
    a = labelac.decompress(z, dtype, shape)

JData: ``_ArrayZipType_: "labelac"`` (``jdata.encode(..., compression="labelac")``). Version-2
streams (slabelac, :mod:`jdata.slabelac`) are decoded too.
"""

import numpy as np

__all__ = ["encode", "decode", "compress", "decompress"]

M = 1 << 16          # the scale of every quantized table
LOW = 1 << 16        # rANS states live in [LOW, 2^32)
INC = 128            # added to a coded symbol's count
VOTE = 128           # a new context's start for each neighbour's label
LIMIT = 65535        # a context is halved while its total is above this
MAX_SYMBOLS = 65536  # the distinct values the codec takes
MAX_LANES = 256      # the encoder's most lanes (one per 8192 elements, at least 1)

_U64 = np.uint64


def _varint(v):
    out = bytearray()
    while v >= 0x80:
        out.append((v & 0x7F) | 0x80)
        v >>= 7
    out.append(v)
    return bytes(out)


def _get_varint(b, at):
    v = shift = 0
    while True:
        if at >= len(b):
            raise ValueError("labelac: the header ends early")
        c = b[at]
        at += 1
        v |= (c & 0x7F) << shift
        if c < 0x80:
            return v, at
        shift += 7
        if shift >= 64:
            raise ValueError("labelac: a malformed number in the header")


def _geometry(count, nx, ny):
    """each element's coordinates, the coding order (wavefront planes, increasing index within
    each) and the planes' bounds in it"""
    i = np.arange(count, dtype=np.int64)
    x = i % nx
    y = (i // nx) % ny
    z = i // (nx * ny)
    t = x + y + z
    order = np.argsort(t, kind="stable")
    bounds = np.searchsorted(t[order], np.arange(int(t[-1]) + 2))
    return order, bounds, x, y, z


class _Model:
    """the adaptive counts of the contexts met so far (a context key: (L * K + U) * K + F)"""

    def __init__(self, K):
        self.K = K
        self.keys = np.zeros(0, np.int64)        # known keys, ascending
        self.rows = np.zeros(0, np.int64)        # their rows in counts
        self.counts = np.zeros((0, K), np.int64)

    def lookup(self, keys):
        """the rows of the distinct keys among keys, and each key's index among them (new
        contexts start at 1 per symbol plus VOTE for each of their neighbours' labels)"""
        uk, inv = np.unique(keys, return_inverse=True)
        pos = np.searchsorted(self.keys, uk)
        if len(self.keys):
            known = (pos < len(self.keys)) & (self.keys[np.minimum(pos, len(self.keys) - 1)] == uk)
        else:
            known = np.zeros(len(uk), bool)
        new = uk[~known]
        if len(new):
            K = self.K
            init = np.ones((len(new), K), np.int64)
            r = np.arange(len(new))
            for nb in (new // (K * K), (new // K) % K, new % K):
                np.add.at(init, (r, nb), VOTE)
            start = self.counts.shape[0]
            self.counts = np.vstack([self.counts, init])
            keys = np.concatenate([self.keys, new])
            rows = np.concatenate([self.rows, np.arange(start, start + len(new))])
            o = np.argsort(keys, kind="stable")
            self.keys, self.rows = keys[o], rows[o]
            pos = np.searchsorted(self.keys, uk)
        return self.rows[pos], inv

    def tables(self, rows):
        """the quantized frequencies (summing to M) and starts of the given rows"""
        c = self.counts[rows]
        f = 1 + (c * (M - self.K)) // c.sum(1, keepdims=True)
        f[np.arange(len(rows)), np.argmax(c, 1)] += M - f.sum(1)
        return f, np.cumsum(f, 1) - f

    def update(self, rows, syms):
        """after a plane: its symbols counted, and the contexts it touched halved while too big"""
        np.add.at(self.counts, (rows, syms), INC)
        touched = np.unique(rows)
        while len(touched):
            big = touched[self.counts[touched].sum(1) > LIMIT]
            if not len(big):
                break
            self.counts[big] = (self.counts[big] + 1) >> 1
            touched = big


def _neighbours(sym, j, x, y, z, nx, ny, K):
    """the context keys of elements j (K symbols)"""
    lft = np.where(x[j] > 0, sym[np.maximum(j - 1, 0)], 0)
    up = np.where(y[j] > 0, sym[np.maximum(j - nx, 0)], 0)
    frt = np.where(z[j] > 0, sym[np.maximum(j - nx * ny, 0)], 0)
    return (lft * K + up) * K + frt


def encode(data, es, nx, ny=1):
    """labelac bytes of data (bytes of es-byte little-endian elements, es 1, 2, 4 or 8; nx the
    fastest-varying dimension, ny the next)"""
    if es not in (1, 2, 4, 8):
        raise ValueError("labelac: elements must be 1, 2, 4 or 8 bytes")
    data = bytes(data)
    if len(data) % es:
        raise ValueError("labelac: the data is not a whole number of elements")
    a = np.frombuffer(data, dtype="<u%d" % es)
    count = len(a)
    nx, ny = max(int(nx), 1), max(int(ny), 1)
    if count and count % (nx * ny):
        nx, ny = count, 1  # a shape that does not fit: one row
    values, sym = np.unique(a, return_inverse=True)
    K = len(values)
    if K > MAX_SYMBOLS:
        raise ValueError("labelac: more than 65536 distinct values (not a label array)")
    out = bytearray([1]) + _varint(es) + _varint(nx) + _varint(ny) + _varint(count) + _varint(K)
    out += values.astype("<u%d" % es).tobytes()
    if K <= 1 or count == 0:
        return bytes(out)
    sym = sym.astype(np.int64).ravel()
    order, bounds, x, y, z = _geometry(count, nx, ny)
    key = _neighbours(sym, np.arange(count), x, y, z, nx, ny, K)
    # every position's frequency and start, plane by plane (the counts from before the plane)
    F = np.empty(count, np.int64)
    C = np.empty(count, np.int64)
    m = _Model(K)
    for p in range(len(bounds) - 1):
        lo, hi = bounds[p], bounds[p + 1]
        j = order[lo:hi]
        rows, inv = m.lookup(key[j])
        f, c = m.tables(rows)
        s = sym[j]
        F[lo:hi] = f[inv, s]
        C[lo:hi] = c[inv, s]
        m.update(rows[inv], s)
    # interleaved rANS, from the last position to the first: position j in lane j % N
    N = max(1, min(MAX_LANES, count >> 13))
    state = np.full(N, LOW, _U64)
    blocks = []
    for r in range((count - 1) // N, -1, -1):
        n = min(N, count - r * N)
        f = F[r * N:r * N + n].astype(_U64)
        xs = state[:n]
        emit = xs >= (f << _U64(16))
        blocks.append(xs[emit].astype("<u2"))
        xs[emit] >>= _U64(16)
        state[:n] = (xs // f) * _U64(M) + xs % f + C[r * N:r * N + n].astype(_U64)
    out += _varint(N) + state.astype("<u4").tobytes()
    out += b"".join(b.tobytes() for b in reversed(blocks))
    return bytes(out)


def decode(stream):
    """the bytes a labelac stream holds"""
    b = bytes(stream)
    if b and b[0] == 2:  # (version 2: slabelac)
        from .slabelac import decode as _slabelac_decode

        return _slabelac_decode(b)
    if not b or b[0] != 1:
        raise ValueError("labelac: not a version-1 stream")
    at = 1
    es, at = _get_varint(b, at)
    nx, at = _get_varint(b, at)
    ny, at = _get_varint(b, at)
    count, at = _get_varint(b, at)
    K, at = _get_varint(b, at)
    if es not in (1, 2, 4, 8) or nx == 0 or ny == 0 or (count and count % (nx * ny)) or K > MAX_SYMBOLS or (count and K == 0):
        raise ValueError("labelac: a malformed header")
    if len(b) - at < K * es:
        raise ValueError("labelac: the value table ends early")
    values = np.frombuffer(b, dtype="<u%d" % es, count=K, offset=at)
    at += K * es
    if count == 0:
        return b""
    if K == 1:
        return np.full(count, values[0], dtype="<u%d" % es).tobytes()
    N, at = _get_varint(b, at)
    if N == 0 or N > count or len(b) - at < 4 * N:
        raise ValueError("labelac: a malformed lane count")
    state = np.frombuffer(b, dtype="<u4", count=N, offset=at).astype(_U64)
    at += 4 * N
    words = np.frombuffer(b, dtype="<u2", count=(len(b) - at) // 2, offset=at).astype(_U64)
    wp = 0
    order, bounds, x, y, z = _geometry(count, nx, ny)
    sym = np.zeros(count, np.int64)
    m = _Model(K)
    mask = _U64(0xFFFF)
    for p in range(len(bounds) - 1):
        lo, hi = bounds[p], bounds[p + 1]
        j = order[lo:hi]
        rows, inv = m.lookup(_neighbours(sym, j, x, y, z, nx, ny, K))
        f, c = m.tables(rows)
        s_plane = np.empty(hi - lo, np.int64)
        # N consecutive positions at a time: distinct lanes, words read in position order
        for g in range(lo, hi, N):
            ge = min(g + N, hi)
            lanes = np.arange(g, ge) % N
            xs = state[lanes]
            slot = (xs & mask).astype(np.int64)
            ci = inv[g - lo:ge - lo]
            s = (c[ci] <= slot[:, None]).sum(1) - 1
            xs = f[ci, s].astype(_U64) * (xs >> _U64(16)) + (slot - c[ci, s]).astype(_U64)
            need = np.nonzero(xs < LOW)[0]
            if len(need):
                if wp + len(need) > len(words):
                    raise ValueError("labelac: the data ends early")
                xs[need] = (xs[need] << _U64(16)) | words[wp:wp + len(need)]
                wp += len(need)
            state[lanes] = xs
            s_plane[g - lo:ge - lo] = s
        sym[j] = s_plane
        m.update(rows[inv], s_plane)
    return values[sym].astype("<u%d" % es).tobytes()


def compress(a):
    """labelac bytes of an integer (or bool) numpy array, in its row-major order"""
    a = np.ascontiguousarray(a)
    if a.dtype == bool:
        a = a.view(np.uint8)
    if a.dtype.kind not in "iu":
        raise ValueError("labelac: a label array must hold integers")
    nx = a.shape[-1] if a.ndim >= 1 else 1
    ny = a.shape[-2] if a.ndim >= 2 else 1
    return encode(a.astype(a.dtype.newbyteorder("<")).tobytes(), a.dtype.itemsize, nx, ny)


def decompress(stream, dtype=None, shape=None):
    """the array a labelac stream holds (dtype and shape given; else unsigned bytes of its size)"""
    raw = decode(stream)
    if dtype is None:
        es = bytes(stream)[1]
        dtype = "<u%d" % es
    a = np.frombuffer(raw, dtype=np.dtype(dtype).newbyteorder("<"))
    return a.reshape(shape) if shape is not None else a

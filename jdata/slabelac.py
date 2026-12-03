"""slabelac (experimental): labelac for sparse labels, where most of an array is regions of one label

The array's 4 x 4 x 4 blocks of one label are coded first, as a coarse label array of their own
(labelac's model, with one more symbol: "mixed"); then only the elements of the mixed blocks, as
labelac codes an array (wavefront planes, neighbour contexts), the single-label blocks' elements left
out, with a rANS lane per 2048 positions rather than 8192. About as small as labelac, and about 1.5
times as fast to decode in compiled code, 3 times here. The format is jdai's
(src/labelac.cpp: labelac's stream version 2), byte for byte.

    stream = slabelac.encode(data, es, nx, ny)   # bytes of es-byte elements, two fastest dims
    data = slabelac.decode(stream)               # the bytes back
    z = slabelac.compress(a)                     # an integer numpy array (its shape gives nx, ny)
    a = slabelac.decompress(z, dtype, shape)

Both passes are vectorized with numpy (a loop over planes and over groups of rANS lanes); zmat's
compiled decoder (``pip install zmat``) is used when it is installed and has slabelac. JData:
``_ArrayZipType_: "slabelac"`` (``jdata.encode(..., compression="slabelac")``).
"""

import numpy as np

from .labelac import LOW, M, MAX_LANES, MAX_SYMBOLS, _Model, _get_varint, _varint, _U64

__all__ = ["encode", "decode", "compress", "decompress"]

BITS = 2  # the blocks' edge is 2^BITS


def _coords(count, nx, ny):
    i = np.arange(count, dtype=np.int64)
    return i % nx, (i // nx) % ny, i // (nx * ny)


def _keys(sym, x, y, z, nx, ny, K):
    """every element's context key (L * K + U) * K + F"""
    n = len(sym)
    i = np.arange(n)
    lft = np.where(x > 0, sym[np.maximum(i - 1, 0)], 0)
    up = np.where(y > 0, sym[np.maximum(i - nx, 0)], 0)
    frt = np.where(z > 0, sym[np.maximum(i - nx * ny, 0)], 0)
    return (lft * K + up) * K + frt


def _grid(nx, ny, nz, bits):
    return ((nx - 1) >> bits) + 1, ((ny - 1) >> bits) + 1, ((nz - 1) >> bits) + 1


def _pass(key, sym, order, bounds, K):
    """the frequency and start of every position, group by group (order[bounds[g]:bounds[g+1]]),
    each group with the counts from before it, which it then updates"""
    F = np.empty(len(order), np.int64)
    C = np.empty(len(order), np.int64)
    m = _Model(K)
    for g in range(len(bounds) - 1):
        lo, hi = bounds[g], bounds[g + 1]
        if hi <= lo:
            continue
        j = order[lo:hi]
        rows, inv = m.lookup(key[j])
        f, c = m.tables(rows)
        s = sym[j]
        F[lo:hi] = f[inv, s]
        C[lo:hi] = c[inv, s]
        m.update(rows[inv], s)
    return F, C


def _blocks(sym, x, y, z, nb, K):
    """each element's block, and each block's symbol (its elements' one symbol, or K)"""
    bi = (x >> BITS) + nb[0] * ((y >> BITS) + nb[1] * (z >> BITS))
    n = nb[0] * nb[1] * nb[2]
    lo = np.full(n, np.iinfo(np.int64).max, np.int64)
    hi = np.full(n, -1, np.int64)
    np.minimum.at(lo, bi, sym)
    np.maximum.at(hi, bi, sym)
    return bi, np.where(lo == hi, lo, K)


def encode(data, es, nx, ny=1):
    """slabelac bytes of data (bytes of es-byte little-endian elements, es 1, 2, 4 or 8; nx the
    fastest-varying dimension, ny the next)"""
    if es not in (1, 2, 4, 8):
        raise ValueError("slabelac: elements must be 1, 2, 4 or 8 bytes")
    data = bytes(data)
    if len(data) % es:
        raise ValueError("slabelac: the data is not a whole number of elements")
    a = np.frombuffer(data, dtype="<u%d" % es)
    count = len(a)
    nx, ny = max(int(nx), 1), max(int(ny), 1)
    if count and count % (nx * ny):
        nx, ny = count, 1  # a shape that does not fit: one row
    values, sym = np.unique(a, return_inverse=True)
    K = len(values)
    if K > MAX_SYMBOLS:
        raise ValueError("slabelac: more than 65536 distinct values (not a label array)")
    out = bytearray([2]) + _varint(es) + _varint(nx) + _varint(ny) + _varint(count) + _varint(K)
    out += values.astype("<u%d" % es).tobytes()
    if K <= 1 or count == 0:
        return bytes(out)
    sym = sym.astype(np.int64).ravel()
    nz = count // (nx * ny)
    x, y, z = _coords(count, nx, ny)
    nb = _grid(nx, ny, nz, BITS)
    bi, block = _blocks(sym, x, y, z, nb, K)
    # the block pass: version 1 over the grid of block symbols (K + 1 of them), plane by plane
    qx, qy, qz = _coords(len(block), nb[0], nb[1])
    t = qx + qy + qz
    order = np.argsort(t, kind="stable")
    bounds = np.searchsorted(t[order], np.arange(int(t[-1]) + 2))
    Fb, Cb = _pass(_keys(block, qx, qy, qz, nb[0], nb[1], K + 1), block, order, bounds, K + 1)
    # the element pass: the mixed blocks' elements in version 1's order (wavefront planes, increasing
    # index in each), the single-label blocks' elements left out
    mixed = np.nonzero(block[bi] == K)[0]
    t = (x + y + z)[mixed]
    o = np.argsort(t, kind="stable")
    order = mixed[o]
    bounds = np.searchsorted(t[o], np.arange(nx + ny + nz - 1))
    Fe, Ce = _pass(_keys(sym, x, y, z, nx, ny, K), sym, order, bounds, K)
    F = np.concatenate([Fb, Fe])
    C = np.concatenate([Cb, Ce])
    P = len(F)
    # interleaved rANS, from the last position to the first: position j in lane j % N
    N = max(1, min(MAX_LANES, P >> 11))  # (a lane per 2048 positions: labelac takes 8192)
    state = np.full(N, LOW, _U64)
    chunks = []
    for r in range((P - 1) // N, -1, -1):
        n = min(N, P - r * N)
        f = F[r * N:r * N + n].astype(_U64)
        xs = state[:n]
        emit = xs >= (f << _U64(16))
        chunks.append(xs[emit].astype("<u2"))
        xs[emit] >>= _U64(16)
        state[:n] = (xs // f) * _U64(M) + xs % f + C[r * N:r * N + n].astype(_U64)
    out += _varint(BITS) + _varint(N) + state.astype("<u4").tobytes()
    out += b"".join(c.tobytes() for c in reversed(chunks))
    return bytes(out)


def _zmat_decode(b):
    try:
        import zmat
    except ImportError:
        return None
    try:
        return bytes(zmat.decompress(b, method="slabelac"))
    except Exception:
        return None


def decode(stream):
    """the bytes a slabelac stream holds"""
    b = bytes(stream)
    if not b or b[0] != 2:
        raise ValueError("slabelac: not a version-2 stream")
    at = 1
    es, at = _get_varint(b, at)
    nx, at = _get_varint(b, at)
    ny, at = _get_varint(b, at)
    count, at = _get_varint(b, at)
    K, at = _get_varint(b, at)
    if es not in (1, 2, 4, 8) or nx == 0 or ny == 0 or (count and count % (nx * ny)) or K > MAX_SYMBOLS or (count and K == 0):
        raise ValueError("slabelac: a malformed header")
    if len(b) - at < K * es:
        raise ValueError("slabelac: the value table ends early")
    values = np.frombuffer(b, dtype="<u%d" % es, count=K, offset=at)
    at += K * es
    if count == 0:
        return b""
    if K == 1:
        return np.full(count, values[0], dtype="<u%d" % es).tobytes()
    fast = _zmat_decode(b)
    if fast is not None and len(fast) == count * es:
        return fast
    bits, at = _get_varint(b, at)
    if bits > 6:
        raise ValueError("slabelac: a malformed block size")
    nz = count // (nx * ny)
    nb = _grid(nx, ny, nz, bits)
    nblocks = nb[0] * nb[1] * nb[2]
    N, at = _get_varint(b, at)
    if N == 0 or N > count + nblocks or len(b) - at < 4 * N:
        raise ValueError("slabelac: a malformed lane count")
    state = np.frombuffer(b, dtype="<u4", count=N, offset=at).astype(_U64)
    at += 4 * N
    words = np.frombuffer(b, dtype="<u2", count=(len(b) - at) // 2, offset=at).astype(_U64)

    # the block pass: version 1 over the block grid, K + 1 symbols, a plane at a time
    block, wp = _decode_planes(state, words, 0, N, nb[0], nb[1], nblocks, K + 1)

    # the single-label blocks' elements; then the mixed blocks' elements, in version 1's order
    x, y, z = _coords(count, nx, ny)
    bi = (x >> bits) + nb[0] * ((y >> bits) + nb[1] * (z >> bits))
    sym = block[bi]
    del bi
    sym, wp = _decode_planes(state, words, wp, N, nx, ny, count, K, sym, sym == K, nblocks, (x, y, z))
    return values[sym].astype("<u%d" % es).tobytes()


def _decode_planes(state, words, wp, N, nx, ny, count, K, sym=None, keep=None, pos0=0, coords=None):
    """labelac version 1's decoding of an nx x ny x (count / nx ny) array of K symbols into sym, a
    plane at a time; with keep, only the elements where it is true (the others known); the pass's
    first position is pos0 of the stream"""
    x, y, z = coords if coords is not None else _coords(count, nx, ny)
    t = x + y + z
    sel = np.arange(count) if keep is None else np.nonzero(keep)[0]
    o = np.argsort(t[sel], kind="stable")
    order = sel[o]
    bounds = np.searchsorted(t[sel][o], np.arange(int(t[-1]) + 2))
    del t, sel, o
    sym = np.zeros(count, np.int64) if sym is None else sym.astype(np.int64)
    m = _Model(K)
    mask = _U64(0xFFFF)
    for p in range(len(bounds) - 1):
        lo, hi = bounds[p], bounds[p + 1]
        j = order[lo:hi]
        lft = np.where(x[j] > 0, sym[np.maximum(j - 1, 0)], 0)
        up = np.where(y[j] > 0, sym[np.maximum(j - nx, 0)], 0)
        frt = np.where(z[j] > 0, sym[np.maximum(j - nx * ny, 0)], 0)
        rows, inv = m.lookup((lft * K + up) * K + frt)
        f, c = m.tables(rows)
        s_plane = np.empty(hi - lo, np.int64)
        for g in range(lo, hi, N):
            ge = min(g + N, hi)
            lanes = (pos0 + np.arange(g, ge)) % N
            xs = state[lanes]
            slot = (xs & mask).astype(np.int64)
            ci = inv[g - lo:ge - lo]
            s = (c[ci] <= slot[:, None]).sum(1) - 1
            xs = f[ci, s].astype(_U64) * (xs >> _U64(16)) + (slot - c[ci, s]).astype(_U64)
            need = np.nonzero(xs < LOW)[0]
            if len(need):
                if wp + len(need) > len(words):
                    raise ValueError("slabelac: the data ends early")
                xs[need] = (xs[need] << _U64(16)) | words[wp:wp + len(need)]
                wp += len(need)
            state[lanes] = xs
            s_plane[g - lo:ge - lo] = s
        sym[j] = s_plane
        m.update(rows[inv], s_plane)
    return sym, wp


def compress(a):
    """slabelac bytes of an integer (or bool) numpy array, in its row-major order"""
    a = np.ascontiguousarray(a)
    if a.dtype == bool:
        a = a.view(np.uint8)
    if a.dtype.kind not in "iu":
        raise ValueError("slabelac: a label array must hold integers")
    nx = a.shape[-1] if a.ndim >= 1 else 1
    ny = a.shape[-2] if a.ndim >= 2 else 1
    return encode(a.astype(a.dtype.newbyteorder("<")).tobytes(), a.dtype.itemsize, nx, ny)


def decompress(stream, dtype=None, shape=None):
    """the array a slabelac stream holds (dtype and shape given; else unsigned bytes of its size)"""
    raw = decode(stream)
    if dtype is None:
        dtype = "<u%d" % bytes(stream)[1]
    a = np.frombuffer(raw, dtype=np.dtype(dtype).newbyteorder("<"))
    return a.reshape(shape) if shape is not None else a

"""Minimal binary writer for the OpenType layout tables we need (GSUB with feature variations).

Everything goes through Extension lookups. Most rules are "reverse chaining" single
substitutions, which carry their replacements inline and so need no helper lookups.
"""
import struct
import numpy as np

be = lambda a: np.asarray(a, dtype=">u2").tobytes()
u16 = lambda *v: struct.pack(f">{len(v)}H", *v)


def coverage(gids):
    g = np.unique(np.asarray(list(gids), dtype=np.int64))
    assert len(g)
    cut = np.where(np.diff(g) != 1)[0]
    lo, hi = g[np.r_[0, cut + 1]], g[np.r_[cut, len(g) - 1]]
    if 6 * len(lo) < 2 * len(g):
        start = np.r_[0, np.cumsum(hi - lo + 1)[:-1]]
        return u16(2, len(lo)) + be(np.stack([lo, hi, start], 1).ravel())
    return u16(1, len(g)) + be(g)


class Blob:
    """Header of 16-bit fields where some are offsets to sub-blobs appended (and shared) after it."""
    def __init__(self):
        self.f, self.sub, self.at = [], b"", {}

    def num(self, *v):
        self.f.extend(int(x) for x in v)

    def off(self, data):
        self.f.append(data)

    def done(self):
        size = 2 * len(self.f)
        out, tail, at = [], [], {}
        pos = size
        for x in self.f:
            if isinstance(x, bytes):
                if x not in at:
                    at[x] = pos
                    tail.append(x)
                    pos += len(x)
                assert at[x] < 65536, "subtable offset overflow"
                out.append(at[x])
            else:
                out.append(x)
        return be(out) + b"".join(tail)


def single(mp):
    k = sorted(mp)
    b = Blob(); b.num(2); b.off(coverage(k)); b.num(len(k), *[mp[i] for i in k])
    return 1, b.done()


def multiple(mp):
    k = sorted(mp)
    b = Blob(); b.num(1); b.off(coverage(k)); b.num(len(k))
    for i in k:
        b.off(u16(len(mp[i]), *mp[i]))
    return 2, b.done()


def ligature(sets):
    """{first glyph: [(rest tuple, result)]}"""
    k = sorted(sets)
    b = Blob(); b.num(1); b.off(coverage(k)); b.num(len(k))
    for i in k:
        s = Blob(); s.num(len(sets[i]))
        for rest, res in sorted(sets[i], key=lambda q: -len(q[0])):
            s.off(u16(res, len(rest) + 1, *rest))
        b.off(s.done())
    return 4, b.done()


def chain(back, inp, look, idx):
    """Coverage-based chained rule on one glyph; back is nearest first; idx = helper lookup."""
    b = Blob(); b.num(3, len(back))
    for c in back: b.off(c)
    b.num(1); b.off(inp); b.num(len(look))
    for c in look: b.off(c)
    b.num(1, 0, idx)
    return 6, b.done()


def reverse(back, mp, look):
    """Contextual glyph-for-glyph map with the replacements inline."""
    assert len(back) <= 64 and len(look) <= 64
    k = sorted(mp)
    b = Blob(); b.num(1); b.off(coverage(k)); b.num(len(back))
    for c in back: b.off(c)
    b.num(len(look))
    for c in look: b.off(c)
    b.num(len(k), *[mp[i] for i in k])
    return 8, b.done()


def lookup_list(lookups):
    """lookups: list of lists of (type, bytes). Places the small headers so all 16-bit offsets fit."""
    n = len(lookups)
    head = [6 + 2 * len(s) for s in lookups]
    ext = [8 * len(s) for s in lookups]
    # choose how many leading lookups keep their extension records beside their header
    for near in range(n, -1, -1):
        pos, hpos, epos = 2 + 2 * n, [0] * n, [0] * n
        for i in range(near):
            hpos[i] = pos; epos[i] = pos + head[i]; pos += head[i] + ext[i]
        for i in range(near, n):
            hpos[i] = pos; pos += head[i]
        for i in range(near, n):
            epos[i] = pos; pos += ext[i]
        if max(hpos) < 65536 and all(epos[i] + ext[i] - hpos[i] < 65536 for i in range(n)):
            break
    else:
        raise ValueError(f"too many rules: {sum(map(len, lookups))}")
    out = bytearray(pos)
    out[0:2 + 2 * n] = u16(n, *hpos)
    data, at = [], {}
    for i, subs in enumerate(lookups):
        assert len({t for t, _ in subs}) == 1
        out[hpos[i]:hpos[i] + head[i]] = u16(7, 0, len(subs), *[epos[i] + 8 * j - hpos[i] for j in range(len(subs))])
        for j, (t, b) in enumerate(subs):
            if b not in at:
                at[b] = pos; data.append(b); pos += len(b)
            e = epos[i] + 8 * j
            out[e:e + 8] = struct.pack(">HHL", 1, t, at[b] - e)
    return bytes(out) + b"".join(data)


def gsub(lookups, tag, default, variations):
    """variations: list of (conditions [(axis, lo, hi) in F2Dot14 units], lookup ids)."""
    lang = u16(0, 0xFFFF, 1, 0)
    script = u16(4, 0) + lang
    scripts = u16(2) + b"DFLT" + u16(14) + b"latn" + u16(14) + script
    feature = lambda ids: u16(0, len(ids), *sorted(ids))
    features = u16(1) + tag.encode() + u16(8) + feature(default)
    look = lookup_list(lookups)
    recs, body = [], b""
    first = 8 + 8 * len(variations)
    for conds, ids in variations:
        cs = u16(len(conds)) + b"".join(struct.pack(">L", 2 + 4 * len(conds) + 8 * i) for i in range(len(conds)))
        cs += b"".join(struct.pack(">HHhh", 1, *c) for c in conds)
        fs = struct.pack(">HHHHL", 1, 0, 1, 0, 12) + feature(ids)
        recs.append(struct.pack(">LL", first + len(body), first + len(body) + len(cs)))
        body += cs + fs
    var = struct.pack(">HHL", 1, 0, len(variations)) + b"".join(recs) + body
    h = 14
    return struct.pack(">HHHHHL", 1, 1, h, h + len(scripts), h + len(scripts) + len(features),
                       h + len(scripts) + len(features) + len(look)) + scripts + features + look + var

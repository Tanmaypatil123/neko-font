"""Compile the model's integer tables into an OpenType font. No code or images run at display time.

text   "black cat walk|" + 50 noise characters U+0100..U+017F (24 cells, 2 for the plan, 24 cells)
GSUB   words -> a state glyph; number the noise characters; sample the two plan tokens;
       8 denoising steps, each: give every active cell one working glyph, fold in the class of
       plan 1, plan 2, cell B, cell A, sample with the cell's noise, and turn it into a code;
       then decode codes to 4x4-pixel tiles for frame FRAM and recolour them
GPOS   puts tiles on the grid        COLR/CPAL  paints them
axes   FRAM 0..8 picks the frame (8 = 0), STEP 0..8 stops the denoising early

Working glyphs are one pool shared by every cell and every subject, so adding words costs
codes and tiles, not working glyphs.
"""
import itertools, os, sys, time
import numpy as np
from fontTools.fontBuilder import FontBuilder
from fontTools.pens.ttGlyphPen import TTGlyphPen
from fontTools.ttLib import newTable
from fontTools.ttLib.tables import otTables as ot
from fontTools.ttLib.tables.DefaultTable import DefaultTable
from fontTools.ttLib.tables._f_v_a_r import Axis
import otl, words
import uharfbuzz as hb
from data_palette import PALETTE
from model import Model, GW, GH, CELLS, U, STEPS, T

PX, UPM = 16, 1024
MASK_COLOURS = [(120, 124, 140), (92, 96, 112)]
t0 = time.time()
md = Model()
D, NC = md.D, len(md.book)
M0, M1, M2, M3 = map(int, md.MS)
NM = len(words.MOTIONS)
NS = D // NM
G = md.draw2.shape[1]
site_of = np.repeat(np.arange(D * CELLS), md.ks)
live = (md.ks.reshape(D, CELLS) > 1).any(0)
slot = lambda c: c if c < 24 else c + 2                # plan tokens sit mid-tape, in reach of every cell

# ---------- glyph inventory ----------
names = []


def group(prefix, n):
    a = len(names)
    names.extend(f"{prefix}{i}" for i in range(n))
    return np.arange(a, a + n)


group(".notdef", 1); names[0] = ".notdef"
LET = group("l", 27)                                   # a-z and space
BAR = int(group("bar", 1)[0])
vocab = []                                             # (word, kind, index)
for kind, table in enumerate((words.SUBJECTS[:NS], words.MOTIONS, [w for w, _ in words.COLOURS], [w for w, _ in words.SCENES])):
    vocab += [(w, kind, i) for i, ws in enumerate(table) for w in ws]
WORD = group("w", len(vocab))
sizes = (NS, NM, len(words.COLOURS), len(words.SCENES))
states = list(itertools.product(*[range(-1, n) for n in sizes]))
STATE = dict(zip(states, group("q", len(states))))
styles = list(itertools.product(range(-1, sizes[2]), range(-1, sizes[3])))
BEG = {q: int(i) for q, i in zip([q for q in states if q[0] >= 0 and q[1] >= 0], group("beg", D * len(styles)))}
first_any = len(names)
NEW = int(group("new", 1)[0])
SLOT = group("s", CELLS + 2)
CELL = np.array([SLOT[slot(c)] for c in range(CELLS)])
CODE = group("c", NC)
NOI = group("n", U)
G1, G2 = group("g", D * G).reshape(D, G), group("h", D * G).reshape(D, G)

# rows with a single outcome skip sampling; others get a working glyph
det = (md.draws == md.draws[:, :1]).all(1)
nrow = np.zeros((CELLS,), int); code0 = np.zeros((D, CELLS), int); rowreg = np.zeros(len(md.draws), int)
for c in range(CELLS):
    k = 0
    for d in range(D):
        s = d * CELLS + c
        code0[d, c] = k; k += md.ks[s]
        rows = np.arange(md.rowbase[s], md.rowbase[s + 1])
        rowreg[rows[~det[rows]]] = nrow[c] + np.arange((~det[rows]).sum())
        nrow[c] += (~det[rows]).sum()
KOFF = int(nrow.max())
for d, c in itertools.product(range(D), range(CELLS)):
    s = d * CELLS + c
    rows = np.arange(md.rowbase[s], md.rowbase[s + 1])
    rowreg[rows[det[rows]]] = KOFF + code0[d, c] + md.draws[rows[det[rows]], 0]
pool = max(M0 * M1 * M2, KOFF + int(md.ks.reshape(D, CELLS).sum(0)[live].max()))
REG = group("r", pool)
ANY = otl.coverage(range(first_any, len(names)))
ZED = {s: int(i) for s, i in zip(styles[1:], group("z", len(styles) - 1))}
POS = group("P", CELLS)

# ---------- tiles: background and animal are separate layers, so recolouring adds instead of multiplying ----------
q = md.book.reshape(NC, T, 2, 4, 2, 4).transpose(0, 1, 2, 4, 3, 5).reshape(NC, T, 4, 16)
isbg = np.isin(q, words.BACKGROUND)
cell_y = (site_of % CELLS) // GW * 8
yy = (cell_y[:, None, None] + np.repeat(np.arange(8).reshape(2, 1, 4), 2, 1).reshape(4, 4)[None]).repeat(4, -1)   # code, quarter, pixel
under = np.where(yy >= 41, words.GROUND, words.SKY)[:, None]
EMPTY = 255
layers3 = np.concatenate([np.where(isbg, q, under), np.where(isbg, EMPTY, q)], 2).astype(np.uint8)
tiles, inv = np.unique(layers3.reshape(-1, 16), axis=0, return_inverse=True)
inv = inv.reshape(NC, T, 8)
palette = [tuple(c) for c in PALETTE] + MASK_COLOURS
extra = {}


def colour(rgb):
    if rgb not in extra:
        extra[rgb] = len(palette); palette.append(rgb)
    return extra[rgb]


recol = {("c", i): {k: colour(v) for k, v in m.items()} for i, (_, m) in enumerate(words.COLOURS)}
recol |= {("s", i): {k: colour(v) for k, v in m.items()} for i, (_, m) in enumerate(words.SCENES)}
all_tiles = [tuple(t) for t in tiles.tolist()]
index = {t: i for i, t in enumerate(all_tiles)}


def tile_id(t):
    if t not in index:
        index[t] = len(all_tiles); all_tiles.append(t)
    return index[t]


a, b = len(PALETTE), len(PALETTE) + 1
MASKT, EMPTYT = tile_id((a, a, b, b) * 2 + (b, b, a, a) * 2), tile_id((EMPTY,) * 16)
swap = {}
for key, m in recol.items():
    swap[key] = {}
    for i, t in enumerate(tiles.tolist()):
        n = tuple(m.get(p, p) for p in t)
        if n != tuple(t):
            swap[key][i] = tile_id(n)
TILE = group("t", len(all_tiles))
shapes, layers = {}, []
for t in all_tiles:
    p = np.array(t)
    cols, cnt = np.unique(p[p != EMPTY], return_counts=True)
    cols = cols[np.argsort(-cnt, kind="stable")]
    lay = []
    for i, c in enumerate(cols):                       # the commonest colour fills the whole silhouette first
        m = tuple(((p != EMPTY) if i == 0 else (p == c)).astype(int))
        lay.append((shapes.setdefault(m, f"m{len(shapes)}"), int(c)))
    layers.append(lay)
mask0 = len(names)
names += list(shapes.values())
print(f"glyphs {len(names)}: codes {NC}, shared working pool {pool}, plan {2 * D * G}, tiles {len(all_tiles)}, shapes {len(shapes)}", flush=True)
nlay = sum(map(len, layers)); print(f"colour layers {nlay} (limit 65535)")
assert len(names) < 65535, "too many glyphs: use fewer tiles in prep.py"
assert nlay < 65536, "too many colour layers: use fewer tiles in prep.py"


# ---------- outlines and simple tables ----------
def outline(bits):
    pen = TTGlyphPen(None)
    b = np.array(bits).reshape(4, 4).copy()
    for y, x in itertools.product(range(4), range(4)):
        if b[y, x]:
            x1 = x
            while x1 < 4 and b[y, x1]: x1 += 1
            y1 = y
            while y1 < 4 and b[y1, x:x1].all():
                b[y1, x:x1] = 0; y1 += 1
            l, r, top, bot = x * PX, x1 * PX, -y * PX, -y1 * PX
            pen.moveTo((l, bot)); pen.lineTo((l, top)); pen.lineTo((r, top)); pen.lineTo((r, bot)); pen.closePath()
    return pen.glyph()


blank, square = TTGlyphPen(None).glyph(), outline((1,) * 16)
glyf = {n: blank for n in names}
for i in TILE:
    glyf[names[i]] = square
glyf[names[TILE[EMPTYT]]] = blank
for m, n in shapes.items():
    glyf[n] = outline(m)
fb = FontBuilder(UPM, isTTF=True)
fb.setupGlyphOrder(names)
cmap = {ord(ch): names[LET[i]] for i, ch in enumerate("abcdefghijklmnopqrstuvwxyz ")}
cmap |= {ord(ch.upper()): names[LET[i]] for i, ch in enumerate("abcdefghijklmnopqrstuvwxyz")}
cmap[ord("|")] = names[BAR]
cmap |= {0x100 + j: names[NOI[j]] for j in range(U)}
fb.setupCharacterMap(cmap)
fb.setupGlyf(glyf)
WIDTH, HEIGHT = GW * 8 * PX, GH * 8 * PX
# left side bearing must equal the outline's xMin, or browsers slide the shape sideways
adv = {n: (0, glyf[n].xMin if glyf[n].numberOfContours else 0) for n in names}
for i in BEG.values():
    adv[names[i]] = (WIDTH, 0)                        # the picture's width; tiles are drawn back over it
fb.setupHorizontalMetrics(adv)
fb.setupHorizontalHeader(ascent=HEIGHT, descent=0)
fb.setupNameTable({"familyName": "Neko Real", "styleName": "Regular"})
fb.setupOS2(sTypoAscender=HEIGHT, sTypoDescender=0, usWinAscent=HEIGHT, usWinDescent=0)
fb.setupPost(keepGlyphNames=False)
fb.setupCOLR({names[TILE[i]]: l for i, l in enumerate(layers) if l}, version=0)
fb.setupCPAL([[tuple(v / 255 for v in c) + (1.,) for c in palette]])
fvar = newTable("fvar")
for tag, lo, df, hi in (("FRAM", 0, 0, 8), ("STEP", 0, 8, 8)):
    ax = Axis()
    ax.axisTag, ax.minValue, ax.defaultValue, ax.maxValue = tag, lo, df, hi
    ax.axisNameID = fb.font["name"].addMultilingualName({"en": tag}, ttFont=fb.font, minNameID=256)
    fvar.axes.append(ax)
fb.font["fvar"] = fvar

# ---------- GSUB ----------
LOOK = []


def add(*subs):
    LOOK.append(list(subs))
    return len(LOOK) - 1


cov = otl.coverage
c_noise, c_plan1 = cov(NOI), [cov(G1[d]) for d in range(D)]
prompt_cov = cov([*LET, BAR, *WORD])


def advance(q):
    """What each prompt glyph becomes when the words so far add up to state q."""
    mp = {int(l): int(STATE[q]) for l in LET}
    mp[BAR] = BEG.get(q, int(STATE[q]))
    for (w, kind, i), g in zip(vocab, WORD):
        n = list(q)
        if n[kind] < 0: n[kind] = i
        mp[int(g)] = int(STATE[tuple(n)])
    return otl.single(mp)


h_state = {q: add(advance(q)) for q in states}
h_slot = [add(otl.single({NEW: int(SLOT[i])})) for i in range(CELLS + 2)]
tape_glyphs = [*NOI, *G1.ravel(), *G2.ravel()]
h_zed = {s: add(otl.single({int(g): z for g in tape_glyphs})) for s, z in ZED.items()}

letter = {ch: int(LET[i]) for i, ch in enumerate("abcdefghijklmnopqrstuvwxyz ")}
lig = {}
for (w, _, _), g in zip(vocab, WORD):
    lig.setdefault(letter[w[0]], []).append((tuple(letter[ch] for ch in w[1:]), int(g)))
start = [add(otl.ligature(lig)),
         add(*[otl.chain([cov([STATE[q]])], prompt_cov, [], h_state[q]) for q in states],
             otl.chain([], prompt_cov, [], h_state[(-1,) * 4])),
         add(otl.multiple({int(n): [NEW, int(n)] for n in NOI})),
         add(*[otl.chain([cov(BEG.values())] if i == 0 else [c_noise, cov([SLOT[i - 1]])], cov([NEW]), [], h_slot[i])
               for i in range(CELLS + 2)]),
         add(*[otl.reverse([cov([SLOT[24]])] + [ANY] * 48 + [cov([i for q, i in BEG.items() if q[0] * NM + q[1] == d and q[2] == co])],
                           {int(NOI[j]): int(G1[d, md.draw1[d, co + 1, j]]) for j in range(U)}, []) for d in range(D) for co in range(-1, sizes[2])]),
         add(*[otl.reverse([cov([SLOT[25]]), cov([G1[d, g]])], {int(NOI[j]): int(G2[d, md.draw2[d, g, j]]) for j in range(U)}, [])
               for d in range(D) for g in range(G) if (md.draw1[d] == g).any()])]


def rule(here, targets, mp, tight_back=(), tight_look=()):
    """Reverse rule for a glyph at position `here`, needing coverages at absolute positions `targets`."""
    back, look = list(tight_back), list(tight_look)
    for pos, cv in targets:
        side, i = (back, here - pos - 1) if pos < here else (look, pos - here - 1)
        side.extend([ANY] * (i + 1 - len(side)))
        side[i] = cv
    return otl.reverse(back, mp, look)


reg = lambda i: int(REG[i])
nrules = 0
step_lookups = []
for t in range(STEPS):
    now = [c for c in range(CELLS) if md.when[c] == t]
    act = [c for c in now if live[c]]
    ids = []
    fixed = [c for c in now if not live[c]]
    if fixed:
        ids.append(add(*[rule(1 + 2 * slot(c), [(50, c_plan1[d])], {int(CELL[c]): int(CODE[md.base[d * CELLS + c]])})
                         for c in fixed for d in range(D)]))
    if act:
        extra_at = sorted(slot(c) for c in act)
        shift = lambda sl: sum(x < sl for x in extra_at)
        cell_pos = lambda c: 1 + 2 * slot(c) + shift(slot(c))
        plan_pos = [2 + 2 * k + shift(k) for k in (24, 25)]
        ids.append(add(otl.multiple({int(CELL[c]): [int(CELL[c]), reg(0)] for c in act})))
        r1, r2, r3, r4, rs = [], [], [], [], []
        for c in act:
            here, me = cell_pos(c) + 1, [cov([CELL[c]])]
            S = [d * CELLS + c for d in range(D)]
            for v in range(M0):
                gl = [G1[d, g] for d, s in enumerate(S) for g in np.where(md.cg[s, 0] == v)[0]]
                if gl: r1.append(rule(here, [(plan_pos[0], cov(gl))], {reg(0): reg(v)}, me))
            for v in range(M1):
                gl = [G2[d, g] for d, s in enumerate(S) for g in np.where(md.cg[s, 1] == v)[0]]
                if gl: r2.append(rule(here, [(plan_pos[1], cov(gl))], {reg(x): reg(x * M1 + v) for x in range(M0)}, me))
            jb, ja = md.ctx[c]
            full = np.arange(M0 * M1)
            group_codes = lambda j, k, v: [CODE[md.base[d * CELLS + j] + i] for d, s in enumerate(S)
                                           for i in np.where(md.cc[s, k][:md.ks[d * CELLS + j]] == v)[0]]
            if jb < 0:
                r3.append(rule(here, [], {reg(x): reg(x * M2) for x in full}, me))
            else:
                for v in range(M2):
                    gl = group_codes(jb, 0, v)
                    if gl: r3.append(rule(here, [(cell_pos(jb), cov(gl))], {reg(x): reg(x * M2 + v) for x in full}, me))
            for d, s in enumerate(S):
                dom = (plan_pos[0], c_plan1[d])
                table = md.rowmap[s].reshape(-1, M3)
                uq = np.unique(md.draw1[d])
                pairs = np.unique(md.cg[s, 0][np.repeat(uq, U)] * M1 + md.cg[s, 1][md.draw2[d][uq].ravel()])
                reach = (pairs[:, None] * M2 + np.arange(M2 if jb >= 0 else 1)).ravel()
                if ja >= 0:
                    for v in range(M3):
                        gl = [CODE[md.base[d * CELLS + ja] + i] for i in np.where(md.cc[s, 1][:md.ks[d * CELLS + ja]] == v)[0]]
                        diff = reach[table[reach, v] != md.fallback[s][reach]]
                        if gl and len(diff):
                            r4.append(rule(here, [dom, (cell_pos(ja), cov(gl))],
                                           {reg(x): reg(rowreg[table[x, v]]) for x in diff}, me))
                    r4.append(rule(here, [dom], {reg(x): reg(rowreg[md.fallback[s][x]]) for x in reach}, me))
                else:
                    r4.append(rule(here, [dom], {reg(x): reg(rowreg[table[x, 0]]) for x in reach}, me))
            rows = np.concatenate([np.arange(md.rowbase[s], md.rowbase[s + 1]) for s in S])
            owner = np.repeat(np.arange(D), [md.rowbase[s + 1] - md.rowbase[s] for s in S])
            keep = ~det[rows]
            rows, owner = rows[keep], owner[keep]
            if len(rows):
                out = KOFF + code0[owner, c][:, None] + md.draws[rows]
                w = 1                                  # neighbouring noise values with equal outcomes share a rule
                while w < U and (md.draws[:, ::2 * w] == md.draws[:, w::2 * w]).all(): w *= 2
                for j in range(0, U, w):
                    rs.append(otl.reverse(me, dict(zip(REG[rowreg[rows]].tolist(), REG[out[:, j]].tolist())), [cov(NOI[j:j + w])]))
        for r in (r1, r2, r3, r4, rs):
            if r:
                ids.append(add(*r)); nrules += len(r)
        ids.append(add(otl.ligature({int(CELL[c]): [((reg(KOFF + code0[d, c] + k),), int(CODE[md.base[d * CELLS + c] + k]))
                                                    for d in range(D) for k in range(md.ks[d * CELLS + c])] for c in act})))
    step_lookups.append(ids)

decode = []
for f in range(T):
    mp = {int(CODE[i]): [int(POS[site_of[i] % CELLS])] + TILE[inv[i, f]].tolist() for i in range(NC)}
    mp |= {int(CELL[c]): [int(POS[c])] + [int(TILE[MASKT])] * 4 + [int(TILE[EMPTYT])] * 4 for c in range(CELLS)}
    keys = sorted(mp)
    decode.append(add(*[otl.multiple({k: mp[k] for k in keys[i:i + 2500]}) for i in range(0, len(keys), 2500)]))
c_slot, c_tile = cov([*SLOT, *CODE]), cov(TILE)
zed_carry = add(*[r for s in ZED for r in (
    otl.chain([c_slot, cov([i for q, i in BEG.items() if q[2:] == s])], cov(tape_glyphs), [], h_zed[s]),
    otl.chain([c_slot, cov([ZED[s]])], cov(tape_glyphs), [], h_zed[s]))])
paint = add(*[otl.reverse([], {int(TILE[a]): int(TILE[b]) for a, b in mp.items()},
                          [c_tile] * n + [cov([z for s, z in ZED.items() if s[kind == "s"] == i])])
              for (kind, i), mp in swap.items() if mp for n in (range(4) if kind == "c" else range(4, 8))])


def program(step, frame):
    return start + [i for t in range(step) for i in step_lookups[t]] + [zed_carry, decode[frame], paint]


# lookups run in index order, so the style carry has to come before decoding
order = [i for i in range(len(LOOK)) if i not in (zed_carry, *decode, paint)] + [zed_carry, *decode, paint]
new = {old: i for i, old in enumerate(order)}
ids = lambda p: [new[i] for i in p]
var = []
for step in range(STEPS, -1, -1):
    mid = (step - STEPS) * 2048
    on = (1, max(-16384, mid - 1024), min(16384, mid + 1023))
    for frame in [1, 2, 3, 4, 5, 6, 7, 0]:            # frame 0 last without a frame test: also covers FRAM 8
        var.append(([on] + ([(0, frame * 2048, frame * 2048 + 2047)] if frame else []), ids(program(step, frame))))
raw = DefaultTable("GSUB")
raw.data = otl.gsub([LOOK[i] for i in order], "rlig", ids(program(STEPS, 0)), var)
fb.font["GSUB"] = raw


# ---------- GPOS: a tile's place is set by its cell marker and its index after it ----------
def fcov(g):
    c = ot.Coverage(); c.glyphs = [names[i] for i in g]
    return c


def lk(kind, subs):
    l = ot.Lookup(); l.LookupType, l.LookupFlag, l.SubTable, l.SubTableCount = kind, 0, subs, len(subs)
    return l


PLK, rules, ct = [], [], fcov(TILE)
for axis, count in (("XPlacement", GW * 2), ("YPlacement", GH * 2)):      # 16 columns, then 12 rows; a tile gets one of each
    for i in range(count):
        v = ot.ValueRecord()
        setattr(v, axis, i * 4 * PX - WIDTH if axis[0] == "X" else HEIGHT - i * 4 * PX)
        sp = ot.SinglePos(); sp.Format, sp.Coverage, sp.ValueFormat, sp.Value = 1, ct, 1 if axis[0] == "X" else 2, v
        PLK.append(lk(1, [sp]))
for c in range(CELLS):
    for n in range(8):
        k = n % 4
        ru = ot.ChainPosClassRule()
        ru.Backtrack, ru.BacktrackGlyphCount = [CELLS + 1] * n + [c + 1], n + 1
        ru.Input, ru.InputGlyphCount, ru.LookAhead, ru.LookAheadGlyphCount = [], 1, [], 0
        ru.PosLookupRecord = []
        for idx in ((c % GW) * 2 + k % 2, GW * 2 + (c // GW) * 2 + k // 2):
            rec = ot.PosLookupRecord(); rec.SequenceIndex, rec.LookupListIndex = 0, idx
            ru.PosLookupRecord.append(rec)
        ru.PosCount = 2
        rules.append(ru)
# one class-based table: HarfBuzz ignores a table whose rules list too many glyphs over and over
st = ot.ChainContextPos(); st.Format, st.Coverage = 2, ct
st.BacktrackClassDef, st.InputClassDef, st.LookAheadClassDef = ot.ClassDef(), ot.ClassDef(), ot.ClassDef()
st.BacktrackClassDef.classDefs = {names[p]: c + 1 for c, p in enumerate(POS)} | {names[i]: CELLS + 1 for i in TILE}
st.InputClassDef.classDefs, st.LookAheadClassDef.classDefs = {names[i]: 1 for i in TILE}, {}
cs = ot.ChainPosClassSet(); cs.ChainPosClassRule, cs.ChainPosClassRuleCount = rules, len(rules)
st.ChainPosClassSet, st.ChainPosClassSetCount = [None, cs], 2
PLK.append(lk(8, [st]))
gpos = ot.GPOS(); gpos.Version = 0x00010000
ls = ot.DefaultLangSys(); ls.ReqFeatureIndex, ls.FeatureIndex, ls.FeatureCount, ls.LookupOrder = 0xFFFF, [0], 1, None
gpos.ScriptList = ot.ScriptList(); gpos.ScriptList.ScriptRecord = []
for sc in ("DFLT", "latn"):
    sr = ot.ScriptRecord(); sr.ScriptTag, sr.Script = sc, ot.Script()
    sr.Script.DefaultLangSys, sr.Script.LangSysRecord, sr.Script.LangSysCount = ls, [], 0
    gpos.ScriptList.ScriptRecord.append(sr)
gpos.ScriptList.ScriptCount = 2
fr = ot.FeatureRecord(); fr.FeatureTag, fr.Feature = "dist", ot.Feature()
fr.Feature.FeatureParams, fr.Feature.LookupListIndex, fr.Feature.LookupCount = None, [len(PLK) - 1], 1
gpos.FeatureList = ot.FeatureList(); gpos.FeatureList.FeatureRecord, gpos.FeatureList.FeatureCount = [fr], 1
gpos.LookupList = ot.LookupList(); gpos.LookupList.Lookup, gpos.LookupList.LookupCount = PLK, len(PLK)
fb.font["GPOS"] = newTable("GPOS"); fb.font["GPOS"].table = gpos

out = sys.argv[1] if len(sys.argv) > 1 else "out/NekoReal"
fb.font.save(out + ".ttf")
face = hb.Face(hb.Blob.from_file_path(out + ".ttf"))
assert face.has_layout_substitution and face.has_layout_positioning, "HarfBuzz rejects a layout table"
np.savez(out + "-tiles.npz", tiles=np.array(all_tiles, np.uint8), first_tile=TILE[0], palette=np.array(palette, np.uint8))
print(f"lookups {len(LOOK)}, rules {nrules}, GSUB {len(raw.data) / 1e6:.1f} MB, ttf {os.path.getsize(out + '.ttf') / 1e6:.2f} MB [{time.time() - t0:.0f}s]")

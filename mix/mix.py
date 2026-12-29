"""Find pairs of learned animals whose parts fit: walk = front of A + back of B, sit = head of A + body of B.
Everything moves in whole 4x4 tiles, so mixed animals reuse the font's existing tiles. The join is a stepped
path along tile edges, and a mix is kept only if its join is no more visible than tile edges inside real clips.
  python mix.py [PERCENTILE]"""
import json, sys, numpy as np, torch
dev = "cuda"; z = np.load("out/raw.npz"); P, N = z["clips"], z["names"]; n = len(P)
from shape import fill
P = np.stack([fill(p) for p in P]); np.savez("out/source.npz", clips=P, names=N)          # holes closed
RIGHT = {1, 6, 11, 37, 51, 52, 59, 66, 67, 68}; FRONTAL = {5, 8, 14, 36, 38, 41}
pal = torch.tensor(json.load(open("palette.json")), device=dev, dtype=torch.float32)
X = torch.tensor(P, device=dev).long(); A = X >= 0
C = torch.where(A[..., None], pal[X.clamp(min=0)], 0.)
label = {"cat": ["orange", "black", "white", "grey", "brown"], "dog": ["orange", "black", "white", "brown", "brown"]}
look = [label[k[:3]][int(k[-2:]) % 5] for k in N]
kind = ["_".join(k.split("_")[:2]) for k in N]
from shape import faults, holes, fill
DROP = {47}                                              # learned animals with legs that don't reach the ground (see shape.py)
K = 7                                                    # possible join places per tile row


def shift(v, dx, dy, fill):                              # T,H,W
    r = torch.full_like(v, fill); H, W = v.shape[1:3]
    r[:, max(dy, 0):H + min(dy, 0), max(dx, 0):W + min(dx, 0)] = v[:, max(-dy, 0):H + min(-dy, 0), max(-dx, 0):W + min(-dx, 0)]
    return r


pal1 = torch.cat([pal, torch.zeros(1, 3, device=dev)])     # last row: nothing there


def jump(p, q):
    """How visible is an edge between pixels p and q (palette index, -1 = no animal)?  0..1"""
    a, b = p >= 0, q >= 0
    c = ((pal1[p] - pal1[q]) ** 2).mean(-1).sqrt() / 110
    return torch.where(a & b, c.clamp(max=1), torch.where(a ^ b, 1., 0.)), (a | b).float()


def seam(a, b, first):
    """a: T,R*4,W   b: cfg,T,R*4,W. Best stepped join, a on the low side. -> visibility, cut per tile row, each per cfg."""
    cuts = [first + 4 * k for k in range(K)]; R = a.shape[1] // 4; a = a[None].expand_as(b)
    H = torch.stack([torch.stack(jump(a[..., c - 1], b[..., c])) for c in cuts], -1)                       # 2,cfg,T,y,K
    H = H.view(2, len(b), 8, R, 4, K).sum((2, 4))                                                         # 2,cfg,R,K
    up = torch.stack(jump(a[:, :, 3:-1:4], b[:, :, 4::4])).sum(2); dn = torch.stack(jump(b[:, :, 3:-1:4], a[:, :, 4::4])).sum(2)   # 2,cfg,R-1,W
    x = torch.arange(b.shape[-1], device=dev)
    V = torch.zeros(2, len(b), R - 1, K, K, device=dev)
    for i, ci in enumerate(cuts):
        for j, cj in enumerate(cuts):
            if abs(i - j) == 1: V[:, :, :, i, j] = (up if ci > cj else dn)[..., (x >= min(ci, cj)) & (x < max(ci, cj))].sum(-1)
            elif i != j: V[0, :, :, i, j] = 1e6
    base = .22                                            # subtract an ordinary amount per pixel so longer joins are not free or punished
    best = H[0, :, 0] - 0 * base; back = []
    for r in range(1, R):
        t = best[:, :, None] + V[0, :, r - 1]; m, k = t.min(1); back.append(k); best = m + H[0, :, r]
    tot, k = best.min(1); path = [k]
    for bk in back[::-1]: path.append(bk.gather(1, path[-1][:, None])[:, 0])
    path = torch.stack(path[::-1], 1); idx = torch.arange(len(b), device=dev)
    w = H[1].gather(2, path[..., None])[..., 0].sum(1) + sum(V[1, idx, r, path[:, r], path[:, r + 1]] for r in range(R - 1))
    return torch.where(w > 150, tot / w.clamp(min=1), 9.), torch.tensor(cuts, device=dev)[path]


def natural(v, first):                                    # the same measure on straight tile edges inside one real clip
    r = []
    for k in range(K):
        j, w = jump(v[..., first + 4 * k - 1], v[..., first + 4 * k])
        if w.sum() > 150: r.append(float(j.sum() / w.sum()))
    return r


def build(f, r, ph, dx, dy, cut, walk):
    a, b = X[f], X[r].roll(ph, 0)
    if walk: b = shift(b, dx, 0, -1)
    else: a, b = shift(a, dx, dy, -1).transpose(1, 2), b.transpose(1, 2)
    x = torch.arange(a.shape[2], device=dev); m = x[None] < torch.tensor(cut, device=dev).repeat_interleave(4)[:, None]
    v = torch.where(m[None], a, b)
    return v if walk else v.transpose(1, 2)


if __name__ == "__main__":
    from scipy import ndimage as nd
    pct = float(sys.argv[1]) if len(sys.argv) > 1 else 75
    tf = lambda v, walk: v if walk else v.transpose(-1, -2)
    first = {1: 20, 0: 12}; lim = {}
    for k in sorted(set(kind)):
        q = [t for i in range(n) if kind[i] == k for t in natural(tf(X[i], "walk" in k), first["walk" in k])]
        lim[k] = float(np.percentile(q, pct)); print(k, "natural edges: median %.3f, limit %.3f" % (np.median(q), lim[k]))
    keep = []; why = {k: dict(pairs=0, join=0, shape=0, same=0, kept=0, samecolour=0) for k in lim}
    for f in range(n):
        for r in range(n):
            k = kind[f]; w = why[k]; walking = "walk" in k
            if f == r or f in DROP or r in DROP or kind[r] != k or (f in RIGHT) != (r in RIGHT) or (walking and (f in FRONTAL or r in FRONTAL)): continue
            w["pairs"] += 1; found = []; states = []
            for walk in ((True,) if walking else (False, True)):       # True: front + back, False: head + body
              if not walking and walk and (f in RIGHT or r in FRONTAL): continue
              if walk:
                  cfg = [(ph, dx, 0) for ph in range(8) for dx in (-8, -4, 0, 4, 8)]; a = X[f]; b = torch.stack([shift(X[r].roll(p, 0), dx, 0, -1) for p, dx, _ in cfg]); res = [seam(a, b, 20 if walking else 28)]
              else:
                  res = []; cfg = [(ph, dx, dy) for dx in (-12, -8, -4, 0, 4, 8, 12) for dy in (-4, 0, 4) for ph in (0, 2, 4, 6)]
                  bb = torch.stack([X[r].roll(p, 0) for p in (0, 2, 4, 6)]).transpose(2, 3)
                  res = [seam(shift(X[f], dx, dy, -1).transpose(1, 2), bb, 12) for dx in (-12, -8, -4, 0, 4, 8, 12) for dy in (-4, 0, 4)]
              s = torch.cat([q[0] for q in res]); c = torch.cat([q[1] for q in res])
              state = "join"
              for i in s.argsort()[:12].tolist():
                  if s[i] > lim[k]: break
                  v = build(f, r, *cfg[i], c[i].tolist(), walk).cpu().numpy(); m = v >= 0; state = "shape"
                  xs = np.where(m.any((0, 1)))[0]
                  if xs.min() < 4 or xs.max() > 59 or m[:, :10].any(): continue
                  if any((lambda l, z: z > 1 and np.sort(np.bincount(l.ravel())[1:])[-2] > 12)(*nd.label(t, np.ones((3, 3)))) for t in m): continue
                  lo, gap = faults(v, walking)
                  if lo > 2 or gap > 5 or any(h.sum() > 0 for t in holes(v) for h in t): continue
                  area = m.sum((1, 2)); pa = [float((P[j] >= 0).sum((1, 2)).mean()) for j in (f, r)]
                  if area.min() < .75 * min(pa) or area.max() > 1.25 * max(pa): continue
                  R = build(r, r, cfg[i][0], cfg[i][1] if walk else 0, 0, [0] * (12 if walk else 16), walk).cpu().numpy(); Fm = P[f] if walk else shift(X[f], *cfg[i][1:], -1).cpu().numpy()
                  d = min(((v != q) & (m | (q >= 0))).sum() / (m | (q >= 0)).sum() for q in (R, Fm)); state = "same"
                  if d < (.25 if walking else .15): continue
                  state = "kept"; found.append((f, r, *cfg[i], c[i].tolist(), float(s[i]), walk)); break
              states.append(state)
            if found: keep.append(min(found, key=lambda o: o[6])); w["samecolour"] += look[f] == look[r]
            state = max(states, key=["join", "shape", "same", "kept"].index)
            w[state] += 1
    for k in why: print(k, why[k])
    json.dump(keep, open("out/pairs.json", "w")); print(len(keep), "mixes kept, from", n, "animals")
    V = np.stack([build(*o[:6], o[7]).cpu().numpy() for o in keep]).astype(np.int16)
    np.savez("out/mixes.npz", clips=V, front=[o[0] for o in keep], rear=[o[1] for o in keep], score=[o[6] for o in keep], same=[look[o[0]] == look[o[1]] for o in keep])
    from PIL import Image
    pp = np.concatenate([np.array([(142, 202, 230), (116, 178, 92), (255, 255, 255)]), pal.cpu().numpy()]).astype(np.uint8); g = np.zeros((48, 64), int); g[41:] = 1
    rng = np.random.default_rng(1); rows = []
    for k in lim:
        q = [i for i, o in enumerate(keep) if kind[o[0]] == k]; q = sorted(q, key=lambda i: -keep[i][6])[:24]; q += [None] * (24 - len(q))
        cells = [np.concatenate([pp[np.where(V[i, t] >= 0, V[i, t] + 3, g)][7:46] if i is not None else np.zeros((39, 64, 3), np.uint8) for t in (0, 3)], 1) for i in q]
        rows += [np.concatenate(cells[j:j + 6], 1) for j in range(0, 24, 6)]
    im = np.concatenate(rows); Image.fromarray(im).resize((im.shape[1] * 2, im.shape[0] * 2), 0).save("out/mixes.png")

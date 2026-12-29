"""Is every generated animal, in all 8 frames, exactly one approved animal (learned or mixed)?  Are colour words right?  How varied is it?"""
import numpy as np
from model import Model, noise
from words import names, COLOURS
md = Model(); tr = np.load("out/truth.npz"); n = 4000; u = noise(n, 77)
for d, name in enumerate(names()):
    L = np.load(f"clips/{name}-label.npz"); k = len(L["look"]) // 2; look = L["look"][:k]
    x = md.decode(md.sample(d, u)[-1]).astype(np.int16); a = np.where(x >= 3, x - 3, -1)
    who = md.draw1[d][0][u[:, 0]]; two = md.draw2[d][who, u[:, 1]]; bad = 0; wrong = []; known = 0
    for i in range(n):
        t = tr.get(f"{name}|{who[i]}|{two[i]}") if hasattr(tr, "get") else None
        if t is None: bad += 1; continue
        w = (a[i] != t).sum() / max((t >= 0).sum(), 1); wrong.append(w); known += w == 0
    col = []
    for c in range(len(COLOURS)):
        if md.has_colour[d, c]:
            f = np.unique(md.draw1[d][c + 1]); r = np.unique(md.draw2[d][f]) // 5
            col.append(bool((f < k).all() and (look[f] == c).all() and (look[r] == c).all()))
    kinds = len({(int(f) % k, int(t) // 5) for f, t in zip(who, two)}); every = len({(int(f) % k, int(t) // 5) for f, t in zip(L["who"], L["pos"])})
    print(f"{name}: exact {known}/{n}, unapproved pairs {bad}, worst error {max(wrong) * 100:.1f}% of the animal; different animals {kinds}/{every} (learned {k}); different clips {len(np.unique(x.reshape(n, -1), axis=0))}/{n}; colour words right {sum(col)}/{len(col)}", flush=True)

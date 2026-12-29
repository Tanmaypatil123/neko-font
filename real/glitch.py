"""Every generated animal should be one learned animal, whole. Also: does the colour word pick the right fur?"""
import numpy as np
from model import Model, noise
from words import names, COLOURS
md = Model(); src = np.load("out/source.npz"); P = src["clips"]; N = src["names"]; n = 2000; u = noise(n, 77)
for d, name in enumerate(names()):
    L = np.load(f"clips/{name}-label.npz"); ids = [i for i, k in enumerate(N) if k.startswith(name.replace(" ", "_") + "_")]
    x = md.decode(md.sample(d, u)[-1]).astype(int); a = np.where(x >= 3, x - 3, -1)
    who = md.draw1[d][0][u[:, 0]]; pos = md.draw2[d][who, u[:, 1]]
    ok = sum((a[i] == np.roll(P[ids[who[i]]], (pos[i] - 1) * 8, 2)).all() for i in range(n))
    col = [bool((L["look"][np.unique(md.draw1[d][c + 1])] == c).all()) for c in range(len(COLOURS)) if md.has_colour[d, c]]
    print(f"{name}: {ok}/{n} whole, unbroken animals; {len(np.unique(who))}/{len(ids)} animals used; {len(np.unique(x.reshape(n, -1), axis=0))} different clips; colour words right {sum(col)}/{len(col)}")

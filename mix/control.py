"""The exactness test must be able to fail: change one noise character and it should notice."""
import numpy as np
from fontrun import Font, text
from model import Model, noise
md, f = Model(), Font(); u = noise(60, 3); hit = 0; ch = []
for i in range(60):
    v = u[i].copy(); v[0] = (v[0] + 64) % 128
    ref = md.decode(md.sample(i % md.D, u[i:i + 1])[-1])[0, 0]; img = f.image(text(i % md.D, v), 0)
    x = (f.pal[img] != f.pal[ref]).any(-1); hit += x.any(); ch.append(x.mean() * 100)
print(f"control: changing the first plan character detected in {hit}/60 clips, median {np.median(ch):.1f}% of pixels change")

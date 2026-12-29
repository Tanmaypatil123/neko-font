import sys, numpy as np, torch
from model import Model, noise, CELLS
from glitch import report
from data import sheet
md = Model(sys.argv[1]); tag = sys.argv[2]
for d in range(md.D):
    g = torch.tensor(md.decode(md.sample(d, noise(1000, 500 + d))[-1]))
    report(g, d)
    cv = torch.tensor(md.decode(md.val_codes[:1000, d] + md.base[d * CELLS:(d + 1) * CELLS]))
    var = lambda x: float((x[:500] != x[500:]).float().mean() * 100)       # how different two random clips are
    print(f"  variety (mean difference between two clips): generated {var(g):.2f}%, real {var(cv):.2f}%; unique {len({t.numpy().tobytes() for t in g})}/1000")
    if d < 2 or md.D > 2:
        print("  codec alone on real clips:", end=" "); report(torch.tensor(md.decode(md.val_codes[:1000, d] + md.base[d * CELLS:(d + 1) * CELLS])), d)
    sheet(g[:40, 4].reshape(5, 8, 48, 64), f"out/{tag}_variety{d}.png", scale=2)
    sheet(g[:5], f"out/{tag}_clips{d}.png", scale=2)

"""Font vs integer reference: every pixel of every frame, every intermediate step, and every colour/scene word."""
import sys, time
from multiprocessing import Pool
import numpy as np
import words
from fontrun import Font, text, style_rgb
from model import Model, noise, STEPS

def work(a):
    seed, n = a
    md, f = Model(), Font()
    u = noise(n, seed); m0 = len(style_rgb())
    pal = np.concatenate([f.pal, np.zeros((256 - len(f.pal), 3), np.uint8)]); pal[254] = (1, 2, 3)
    bad = shapes = 0
    for d in range(md.D):
        refs = {}
        for co in range(-1, len(words.COLOURS)):
            tr = md.sample(d, u, co); refs[co] = np.stack([md.decode(tr[t]) for t in range(STEPS + 1)])
        for i in range(n):
            sty = [(-1, -1), ((i + seed) % (len(words.COLOURS) + 1) - 1, (i // 4 + seed) % (len(words.SCENES) + 1) - 1)]
            todo = [(STEPS, k, sty[0]) for k in range(8)] + [(t, (i + t) % 8, sty[t % 2]) for t in range(STEPS)] + [(STEPS, i % 8, sty[1])]
            for t, k, st in todo:
                img = f.image(text(d, u[i], *st), k, t)
                ref = refs[st[0]]
                hidden = ref[t, i, k] == 255
                want = style_rgb(*st)[np.where(hidden, 0, ref[t, i, k])]
                ok = np.where(hidden, (img == m0) | (img == m0 + 1), (pal[img] == want).all(-1))
                bad += int(not ok.all()); shapes += 1
    return bad, shapes

if __name__ == "__main__":
    n, procs = int(sys.argv[1]), int(sys.argv[2])
    t = time.time()
    with Pool(procs) as p:
        r = p.map(work, [(1000 + i, n) for i in range(procs)])
    b, s = map(sum, zip(*r))
    print(f"{s} renders ({n * procs} seeds per subject+motion; all frames, earlier steps, colours, scenes): {b} mismatched [{time.time() - t:.0f}s]")

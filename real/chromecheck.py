"""Compare a real Chrome screenshot of out/check.html with the model, at the centre of every pixel."""
import sys, numpy as np
from PIL import Image
from fontrun import style_rgb
from model import Model, noise
from page_style import sty
a = np.asarray(Image.open(sys.argv[1]).convert("RGB")).astype(int)
GREY = np.array([(120, 124, 140), (92, 96, 112)])
md = Model(); u = noise(24, 2024); bad = tot = 0
for r in range(24):
    tr = md.sample(r % md.D, u[r:r + 1], sty(r)[0])
    for k in range(8):
        fr, st = (k, 8) if r < 12 else ((r + k) % 8, k)
        ref = md.decode(tr[st])[0, fr]; hid = ref == 255
        got = a[r * 96 + 1:r * 96 + 96:2, k * 128 + 1:k * 128 + 128:2]
        want = style_rgb(*sty(r))[np.where(hid, 0, ref)].astype(int)
        ok = np.where(hid, (abs(got[:, :, None] - GREY).max(-1) <= 2).any(-1), abs(got - want).max(-1) <= 2)
        bad += int((~ok).sum()); tot += ok.size
print(f"Chrome: 192 pictures, {tot} pixels compared, {bad} wrong")

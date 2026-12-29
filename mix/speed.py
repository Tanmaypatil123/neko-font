import time, numpy as np
from fontrun import Font, text, NAMES
from model import noise, Model
f = Font(); u = noise(40, 5); d = []; D = Model().D
f.shape(text(0, u[0]), 0)
for i in range(40):
    for m in range(D):
        for k in (0, 3, 7):
            s = text(m, u[i]); t = time.perf_counter(); f.shape(s, k); d.append((time.perf_counter() - t) * 1e3)
print(f"HarfBuzz shaping per frame, {len(d)} runs: median {np.median(d):.1f} ms, p95 {np.percentile(d, 95):.1f} ms, max {max(d):.1f} ms")

"""Training clips from the learned animals (out/source.npz) and their mixes (out/mixes.npz), placed at random under
random clouds. Token 1 = whose front (a second copy of the number when the two halves have different fur words),
token 2 = whose back, and where it stands."""
import numpy as np, json
from words import names as pairs
H, W, T, NPOS = 48, 64, 8, 5
LOOK = {"cat": ["orange", "black", "white", "grey", "brown"], "dog": ["orange", "black", "white", "brown", "brown"]}
COL = {"black": 0, "white": 1, "orange": 2, "brown": 3, "grey": 4}
z = np.load("out/source.npz"); P, N = z["clips"], z["names"]; m = np.load("out/mixes.npz")
rng = np.random.default_rng(0); CL = np.zeros((5, 12), bool)
CL[0, 4:7] = CL[1, 3:9] = CL[2, 1:11] = 1; CL[3] = 1
truth = {}
for name in pairs():
    ids = [i for i, n in enumerate(N) if i != 47 and n.startswith(name.replace(" ", "_") + "_")]; k = len(ids)            # 47: floating legs
    look = [COL[LOOK[name[:3]][int(N[i][-2:]) % 5]] for i in ids]
    rec = [(j, j, P[i]) for j, i in enumerate(ids)]
    rec += [(ids.index(f) + (0 if same else k), ids.index(r), v) for v, f, r, same in zip(m["clips"], m["front"], m["rear"], m["same"]) if f in ids]
    combos = []                                              # every animal at every place where it fits the picture
    for a, b, v in rec:
        xs = np.where((v >= 0).any((0, 1)))[0]
        for q in range(NPOS):
            dx = (q - NPOS // 2) * 4
            if xs.min() + dx >= 0 and xs.max() + dx < W: combos.append((a, b * NPOS + q, np.roll(v, dx, 2)))
    n = 20000; out = np.zeros((n, T, H, W), np.uint8); out[:, :, 41:] = 1
    who = rng.permutation(np.resize(np.arange(len(combos)), n))
    for j in range(n):
        for _ in range(rng.integers(0, 4)):
            x, y, w = rng.integers(-1, 14) * 4, rng.integers(0, 2) * 2, 12
            x0 = max(x, 0); s = CL[:4, x0 - x:min(w, W - x)]
            out[j, :, y:y + 4, x0:x0 + s.shape[1]][:, s] = 2
        p = combos[who[j]][2]; q = p >= 0; out[j][q] = p[q] + 3
    np.save(f"clips/{name}.npy", out)
    np.savez(f"clips/{name}-label.npz", who=np.array([c[0] for c in combos])[who], pos=np.array([c[1] for c in combos])[who], look=np.array(look + [-1] * k), rears=k * NPOS)
    truth |= {f"{name}|{a}|{b}": v for a, b, v in combos}
    print(f"{name}: {k} learned + {len(rec) - k} mixed = {len(rec)} animals, {len(combos)} with places")
np.savez_compressed("out/truth.npz", **truth)

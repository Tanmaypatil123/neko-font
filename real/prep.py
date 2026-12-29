"""Turn cut-out clips (video/good*.npz) into training clips: shared palette, at most 4 colours per 4x4 tile,
a limited set of tiles, then placed at random (left, middle, right) under random clouds.
  python prep.py TILES file.npz [file.npz ...]"""
import json, sys, numpy as np, torch
from words import names as pairs
H, W, T, NCOL = 48, 64, 8, 32
LOOK = {"cat": ["orange", "black", "white", "grey", "brown"], "dog": ["orange", "black", "white", "brown", "brown"]}    # by clip number % 5
COL = {"black": 0, "white": 1, "orange": 2, "brown": 3, "grey": 4}
budget = int(sys.argv[1]); skip = set(open("skip.txt").read().split()) if __import__("os").path.exists("skip.txt") else set()
X, N = [], []
for f in sys.argv[2:]:
    z = np.load(f)
    for k in z.files:
        if k not in skip: X.append(z[k]); N.append(k)
X = np.stack(X).astype(np.float32); A = X[..., 3] > 118; rgb = X[..., :3]
rgb = 255 * (rgb / 255) ** .82; rgb = (rgb + 24 * (1 - rgb.clip(0, 255) / 255) ** 4).clip(14, 250)                     # lift dark fur so it reads at this size
dev = "cuda"; torch.manual_seed(0)


def km(x, k, w=None, it=30):
    w = torch.ones(len(x), device=dev) if w is None else w
    c = x[torch.multinomial(w[:200000], 1)]; far = ((x - c) ** 2).sum(1)
    pick = [c]
    for _ in range(k - 1):
        i = torch.multinomial((far * w)[:2 ** 24] + 1e-6, 1); pick.append(x[i]); far = torch.minimum(far, ((x - x[i]) ** 2).sum(1))
    c = torch.cat(pick)
    for _ in range(it):
        a = torch.cat([torch.cdist(p, c).argmin(1) for p in x.split(8000)])
        s = torch.zeros_like(c).index_add_(0, a, x * w[:, None]); m = torch.zeros(k, device=dev).index_add_(0, a, w)
        c = torch.where(m[:, None] > 0, s / m.clamp(min=1e-6)[:, None], c)
    return a, c


fg = torch.tensor(rgb[A], device=dev); pal = km(fg[torch.randperm(len(fg), device=dev)[:60000]], NCOL)[1]
pal = pal[pal.sum(1).argsort()].round(); json.dump(pal.int().tolist(), open("palette.json", "w"))
t = torch.tensor(np.concatenate([rgb, A[..., None] * 255.], -1), device=dev).view(len(X), T, 12, 4, 16, 4, 4).permute(0, 1, 2, 4, 3, 5, 6).reshape(-1, 16, 4)
used = (t[..., 3] > 0).any(1); V = t[used]; m = V[..., 3] > 0
E = ((V[:, :, None, :3] - pal[None, None]) ** 2).sum(-1) * m[..., None]        # tile, pixel, colour: error
chosen = torch.zeros(len(V), 0, dtype=torch.long, device=dev); cur = torch.full(m.shape, 1e9, device=dev) * m
for _ in range(4):                                                            # greedy choice of 4 colours per tile
    g = torch.minimum(cur[..., None], E).sum(1).argmin(1); chosen = torch.cat([chosen, g[:, None]], 1)
    cur = torch.minimum(cur, E[torch.arange(len(V)), :, g])
q = chosen.gather(1, torch.gather(E, 2, chosen[:, None].expand(-1, 16, -1)).argmin(2)); q = torch.where(m, q, -1)
u, inv, cnt = torch.unique(q, dim=0, return_inverse=True, return_counts=True)
feat = torch.cat([torch.where(u[..., None] >= 0, pal[u.clamp(min=0)], torch.tensor(0., device=dev)), (u >= 0)[..., None] * 260.], -1).flatten(1)
if len(u) > budget:
    a, c = km(feat, budget, cnt.float(), 12)
    med = torch.cat([torch.cdist(p, feat).argmin(1) for p in c.split(1000)]); u2 = u[med[a]]
else: u2 = u
q2 = u2[inv]
err = lambda z: float((((torch.where(z[..., None] >= 0, pal[z.clamp(min=0)], 0.) - V[..., :3]) * (m & (z >= 0))[..., None]) ** 2).sum(-1)[m].mean().div(3).sqrt())
print(f"{len(N)} clips, {len(V)} tiles, {len(u)} distinct, {len(torch.unique(u2, dim=0))} kept; colour error {err(q):.1f} -> {err(q2):.1f} of 255; outline pixels changed {float(((q2 >= 0) != m).float().mean()) * 100:.2f}%")
full = torch.full((len(t), 16), -1, device=dev); full[used] = q2
P = full.view(len(X), T, 12, 16, 4, 4).permute(0, 1, 2, 4, 3, 5).reshape(len(X), T, H, W).cpu().numpy()
np.savez("out/source.npz", clips=P.astype(np.int16), names=np.array(N))
rng = np.random.default_rng(0); CL = np.zeros((5, 12), bool)
CL[0, 4:7] = CL[1, 3:9] = CL[2, 1:11] = 1; CL[3] = 1
meta = {}
for name in pairs():
    ids = [i for i, n in enumerate(N) if n.startswith(name.replace(" ", "_") + "_")]; assert ids, name
    n = 12000; out = np.zeros((n, T, H, W), np.uint8); out[:, :, 41:] = 1
    who = rng.permutation(np.resize(ids, n)); sh = rng.integers(-1, 2, n) * 8
    for j in range(n):
        for _ in range(rng.integers(0, 4)):
            x, y, w = rng.integers(-1, 14) * 4, rng.integers(0, 2) * 2, 12
            x0 = max(x, 0); s = CL[:4, x0 - x:min(w, W - x)]
            out[j, :, y:y + 4, x0:x0 + s.shape[1]][:, s] = 2
        p = np.roll(P[who[j]], sh[j], 2); k = p >= 0; out[j][k] = p[k] + 3
    np.save(f"clips/{name}.npy", out)
    look = [COL[LOOK[name[:3]][int(N[i][-2:]) % 5]] for i in ids]
    meta[name] = dict(ids=ids, look=look); np.savez(f"clips/{name}-label.npz", who=np.searchsorted(ids, who), pos=sh // 8 + 1, look=look)
    print(name, len(ids), "animals; per colour word", [look.count(c) for c in range(5)])
pp = np.concatenate([np.array([(142, 202, 230), (116, 178, 92), (255, 255, 255)]), pal.cpu().numpy()]).astype(np.uint8)
from PIL import Image
show = [pp[np.load(f"clips/{n}.npy", mmap_mode="r")[i, ::2]].reshape(4, H, W, 3).transpose(1, 0, 2, 3).reshape(H, 4 * W, 3) for i in range(6) for n in pairs()]
im = np.concatenate([np.concatenate(show[i:i + 2], 1) for i in range(0, len(show), 2)]); Image.fromarray(im).resize((im.shape[1] * 3, im.shape[0] * 3), 0).save("out/data.png")

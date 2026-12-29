"""Cut the animal out of each clip, reject bad clips, find the best 8-frame loop, shrink to 64x48."""
import cv2, numpy as np, sys
from concurrent.futures import ThreadPoolExecutor as TP
from scipy import ndimage as nd
from PIL import Image
import glob, os, collections
import imageio.v3 as iio
SRC, OUT = sys.argv[1], sys.argv[2]
names = sorted(os.path.basename(p)[:-4] for p in glob.glob(SRC + "/*.mp4") if len(sys.argv) < 4 or sys.argv[3] in p); W, H = 64, 48
cv2.setNumThreads(1)

def load(n):
    x = iio.imread(f"{SRC}/{n}.mp4"); return np.stack([cv2.resize(f, (f.shape[1] // 2, f.shape[0] // 2), interpolation=cv2.INTER_AREA) for f in x])

def mask(f):
    hsv = cv2.cvtColor(f, cv2.COLOR_RGB2HSV).astype(int); h, s, v = hsv[..., 0] * 2, hsv[..., 1], hsv[..., 2]
    bg = (h > 95) & (h < 215) & (s > 70) & (v > 45)
    lab = cv2.cvtColor(f, cv2.COLOR_RGB2LAB)
    m = np.where(bg, cv2.GC_PR_BGD, cv2.GC_PR_FGD).astype(np.uint8)
    core = nd.binary_erosion(~bg, iterations=4); m[core] = cv2.GC_FGD; m[nd.binary_erosion(bg, iterations=8)] = cv2.GC_BGD
    if core.sum() < 300: return ~bg
    cv2.grabCut(f, m, None, np.zeros((1, 65)), np.zeros((1, 65)), 2, cv2.GC_INIT_WITH_MASK)
    return nd.binary_opening((m == 1) | (m == 3), iterations=1)

def process(n):
    x = load(n); ms = np.stack([mask(f) for f in x]); why = []
    keep = np.zeros_like(ms)
    for t, m in enumerate(ms):
        l, k = nd.label(m); a = np.bincount(l.ravel())[1:] if k else np.array([0])
        keep[t] = l == a.argmax() + 1 if k else False
        if t % 10 == 0 and k > 1 and np.sort(a)[-2] > .12 * a.max(): why.append("second animal")
    ar = keep.mean((1, 2)); hh, ww = keep.shape[1:]
    if ar.max() > .6 or ar.min() < .02: return n, None, ["bad cut-out"], None
    cut = (keep[:, 0].sum(1) > 6) | (keep[:, -1].sum(1) > 6) | (keep[:, :, 0].sum(1) > 6) | (keep[:, :, -1].sum(1) > 6)
    cx = np.array([np.where(k)[1].mean() for k in keep]); foot = np.array([np.where(k.any(1))[0].max() for k in keep]); size = np.array([np.ptp(np.where(k.any(1))[0]) for k in keep])
    sm = np.stack([cv2.warpAffine(k.astype(np.float32), np.float32([[.25, 0, ww / 8 - cx[t] * .25], [0, .25, 0]]), (ww // 4, hh // 4)) for t, k in enumerate(keep)])
    walk = "walk" in n; best = None                   # walk: a stretch that ends as it began; sit: forward then back
    for P in range(12, 27, 2) if walk else (16, 20, 24):
        for t in range(0, 60 - P):
            w = slice(t, t + P + 1)
            if cut[w].any() or np.ptp(foot[w]) > .08 * size[w].mean() or ar[w].min() < .82 * ar[w].max(): continue
            area = sm[t].sum(); mid = max(np.abs(sm[t] - sm[u]).sum() for u in range(t + P // 4, t + 3 * P // 4 + 1)) / area
            seam = np.abs(sm[t] - sm[t + P]).sum() / area if walk else 0
            sc = seam - .35 * mid
            if (not walk or (mid > .08 and seam < .16)) and (best is None or sc < best[0]): best = (sc, t, P, seam, mid)
    if best is None: why.append("cropped" if cut.mean() > .5 else "no clean loop")
    if why: return n, None, sorted(set(why)), best
    _, t, P, *_ = best
    idx = [t + round(i * P / 8) for i in range(8)] if walk else [t + round(i * P / 4) for i in (0, 1, 2, 3, 4, 3, 2, 1)]
    drift = np.array([(cx[t + P] - cx[t]) * i / 8 for i in range(8)]) if walk else np.zeros(8)
    bx = [np.where(keep[i]) for i in idx]
    x0, x1 = min(b[1].min() - d for b, d in zip(bx, drift)), max(b[1].max() + 1 - d for b, d in zip(bx, drift)); y0, y1 = min(b[0].min() for b in bx), max(b[0].max() + 1 for b in bx)
    sc = min(47 / (x1 - x0), (33 if walk else 33) / (y1 - y0)); mx = (x0 + x1) / 2; big = 6; fr = []
    for i, d in zip(idx, drift):
        M = np.float32([[sc, 0, W / 2 - (mx + d) * sc], [0, sc, 43 - y1 * sc]]) * big
        rgb = x[i].astype(np.float32); m = nd.binary_erosion(keep[i], iterations=2)
        rgb[..., 1] = np.minimum(rgb[..., 1], rgb[..., 0]); rgb[..., 2] = np.minimum(rgb[..., 2], rgb[..., 0])       # backdrop light on fur
        rgb = cv2.warpAffine(rgb * m[..., None], M, (W * big, H * big)); a = cv2.warpAffine(m.astype(np.float32), M, (W * big, H * big))[..., None]
        full = cv2.warpAffine(keep[i].astype(np.float32), M, (W * big, H * big))[..., None]
        pool = lambda z: z.reshape(H, big, W, big, -1).mean((1, 3))
        al = pool(a); col = pool(rgb) / np.maximum(al, 1e-3); c0 = (al > .02)[..., 0]
        near = nd.distance_transform_edt(~c0, return_indices=True)[1]; col = col[near[0], near[1]]
        fr.append(np.concatenate([col, pool(full) * 255], -1))
    return n, np.stack(fr).clip(0, 255).astype(np.uint8), [], best


if __name__ == "__main__":
    from multiprocessing import Pool
    with Pool(max(2, os.cpu_count() // 2 - 1)) as p: R = p.map(process, names, chunksize=2)
    good = {n: f for n, f, w, b in R if f is not None}; np.savez(OUT + ".npz", **good)
    cnt, ok, why = collections.Counter(), collections.Counter(), collections.defaultdict(collections.Counter)
    for n, f, w, b in R:
        k = "_".join(n.split("_")[:3]) if n.count("_") > 2 else n[:-3]
        cnt[k] += 1; ok[k] += f is not None; why[k].update(w)
    for k in sorted(cnt): print(k, f"kept {ok[k]}/{cnt[k]}", dict(why[k]))
    sky, gr = np.array([142, 202, 230.]), np.array([116, 178, 92.]); bg = np.zeros((H, W, 3)); bg[:41] = sky; bg[41:] = gr
    rows = [np.concatenate(list(np.where(f[..., 3:] > 110, f[..., :3], bg)[::2]), 1) for f in good.values()]
    while len(rows) % 3: rows.append(np.zeros_like(rows[0]))
    c = len(rows) // 3; A = np.concatenate([np.concatenate(rows[i * c:(i + 1) * c], 0) for i in range(3)], 1).astype(np.uint8)
    Image.fromarray(A).resize((A.shape[1] * 2, A.shape[0] * 2), 0).save(OUT + ".png"); print(len(good), "kept, read down each column:", list(good))

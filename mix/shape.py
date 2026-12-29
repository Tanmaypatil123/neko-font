"""Shape faults a viewer would notice: loose pieces, or a front or back half whose legs don't reach the ground."""
import numpy as np
from scipy import ndimage as nd
def holes(v):
    """Sky showing through the body: enclosed gaps, per frame. Gaps that reach the feet are the space between legs."""
    out = []
    for t in v >= 0:
        l, k = nd.label(~t); edge = set(np.unique(np.concatenate([l[0], l[-1], l[:, 0], l[:, -1]])))
        out.append([l == i for i in range(1, k + 1) if i not in edge])
    return out


def fill(v):
    """Close enclosed gaps above the feet with the nearest fur colour, staying inside each 4x4 tile where possible."""
    v = v.copy()
    for t, hs in enumerate(holes(v)):
        for h in hs:
            near = nd.distance_transform_edt(v[t] < 0, return_indices=True)[1]
            for y, x in zip(*np.where(h)):
                b = v[t, y // 4 * 4:y // 4 * 4 + 4, x // 4 * 4:x // 4 * 4 + 4]; q = b[(b >= 0)]
                c = v[t][near[0][y, x], near[1][y, x]]
                v[t, y, x] = c if len(np.unique(q)) < 4 or c in q else np.bincount(q).argmax()
    return v


def faults(v, walk):
    """-> (largest loose piece in pixels, worst gap in pixels between a half's lowest attached pixel and the ground line 42)"""
    loose = gap = 0
    for t in v >= 0:
        l, k = nd.label(t, np.ones((3, 3))); a = np.bincount(l.ravel())[1:]; body = l == a.argmax() + 1
        if k > 1: loose = max(loose, int(np.sort(a)[-2]))
        xs = np.where(body.any(0))[0]; mid = (xs.min() + xs.max()) // 2
        for h in ((body[:, :mid], body[:, mid:]) if walk else (body,)):
            y = np.where(h.any(1))[0]; gap = max(gap, 42 - int(y.max()) if len(y) else 42)
    return loose, gap
if __name__ == "__main__":
    import sys
    m = np.load("out/mixes.npz")
    for title, z in (("before", np.load("out/raw.npz")), ("now", np.load("out/source.npz"))):
        H = [[int(h.sum()) for t in holes(p) for h in t] for p in z["clips"]]
        print(f"learned animals {title}: {sum(bool(h) for h in H)} of {len(H)} have holes, {sum(map(sum, H))} pixels in total, largest {max([max(h) for h in H if h] or [0])}")
    H = [sum(int(h.sum()) for t in holes(p) for h in t) for p in m["clips"]]; G = [faults(p, "walk" in z["names"][f]) for p, f in zip(m["clips"], m["front"])]
    print("mixes:", len(H), "with holes", sum(h > 0 for h in H), "with loose pieces or floating legs", sum(g[0] > 2 or g[1] > 5 for g in G))

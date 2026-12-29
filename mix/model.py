"""Integer reference sampler: the behaviour the font has to reproduce exactly."""
import os
import numpy as np

GW, GH, P, T, U, STEPS = 8, 6, 8, 8, 128, 8
CELLS = GW * GH
TAPE = CELLS + 2                                      # two plan draws, then one per cell


class Model:
    def __init__(self, path=None):
        z = np.load(path or os.environ.get("MODEL", "out/model.npz"))
        for k in z.files:
            setattr(self, k, z[k])
        self.D = len(self.ks) // CELLS

    def sample(self, d, u, colour=-1):
        """u: (n, TAPE) in 0..127. Returns global codes after each step, (STEPS+1, n, CELLS), -1 = masked."""
        n = len(u)
        g1 = self.draw1[d][colour + 1][u[:, 0]]
        g2 = self.draw2[d][g1, u[:, 1]]
        x = np.full((n, CELLS), -1, np.int64)
        out = [x.copy()]
        for t in range(STEPS):
            new = x.copy()
            for c in np.where(self.when == t)[0]:
                s = d * CELLS + c
                key = np.zeros(n, np.int64)
                if self.ks[s] > 1:
                    key = self.cg[s, 0][g1] * self.MS[1] + self.cg[s, 1][g2]
                    for k in (0, 1):
                        key = key * self.MS[2 + k]
                        j = self.ctx[s, k]
                        if j >= 0:
                            key = key + self.cc[s, k][x[:, j] - self.base[d * CELLS + j]]
                new[:, c] = self.base[s] + self.draws[self.rowmap[s, key], u[:, c + 2]]
            x = new
            out.append(x)
        return np.stack(out)

    def decode(self, codes):
        """(n, CELLS) -> (n, T, H, W); masked cells decode to 255."""
        n = len(codes)
        p = self.book[np.maximum(codes, 0)].copy()
        p[codes < 0] = 255
        return p.reshape(n, GH, GW, T, P, P).transpose(0, 3, 1, 4, 2, 5).reshape(n, T, GH * P, GW * P)


def noise(n, seed):
    return np.random.default_rng(seed).integers(0, U, (n, TAPE))

"""Glitch score: share of 5x5 pixel windows that never occur in 20,000 real clips.
A clip counts as glitched when it has more unseen windows than 99% of held-out real clips."""
import sys, numpy as np, torch
from data import clips, NAMES
dev = "cuda"
co = torch.randint(-2**62, 2**62, (25,), device=dev, generator=torch.Generator(device=dev).manual_seed(0))
def hashes(x):                                   # n,T,H,W -> n, windows
    x = x.long() + 1; h = 0
    for i in range(25):
        a, b = divmod(i, 5); h = h + x[:, :, a:48 - 4 + a, b:64 - 4 + b] * co[i]
    return h.flatten(1)
def real_set(d, n=20000):
    s = None
    for i in range(0, n, 500):
        u = torch.unique(hashes(clips(500, d, 40_000_000 + d * 1_000_000 + i)))
        s = u if s is None else torch.unique(torch.cat([s, u]))
    return s
def odd(x, s):
    return torch.cat([(~torch.isin(hashes(q.to(dev)), s)).sum(1) for q in x.split(250)]).float()
def report(gen, d):
    s = real_set(d); r = odd(clips(1000, d, 70_000_000 + d), s); g = odd(gen, s); cut = r.quantile(.99)
    print(f"{NAMES[d]}: glitched clips {100 * (g > cut).float().mean():.1f}% (real {100 * (r > cut).float().mean():.1f}%); unseen windows per clip: generated {g.mean():.1f}, real {r.mean():.2f}", flush=True)
    return g
if __name__ == "__main__":
    z = np.load(sys.argv[1])
    for k in z.files: report(torch.tensor(z[k]), int(k[1:]))

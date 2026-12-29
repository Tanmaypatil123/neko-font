"""Train the video codec, the plan encoder and the masked-diffusion denoiser; export integer tables.

codec     each 8x8-pixel site has a codebook of 8-frame patches learned from clips,
          so one latent code holds appearance and motion for all frames
plan      two discrete tokens per clip: which of G learned clusters its front half and
          its rear half belong to (a mixture model fitted by EM). At run time they are
          sampled first from noise; every cell can read them, which keeps the ears,
          tail, legs and coat of one animal consistent
denoiser  masked diffusion over the 8x6 latent grid with a fixed reveal order: 8 parallel
          steps grow the picture outward from the body (close to autoregressive).
          A cell sees learned classes of both plan tokens and of up to two finished
          cells, so every possible input can be enumerated and compiled
"""
import argparse, time
import numpy as np
import torch
import torch.nn.functional as F
from data import clips, NAMES, W, H, T, PALETTE

GW, GH, P = 8, 6, 8
CELLS = GW * GH
C, U, STEPS = len(PALETTE), 128, 8
dev = "cuda"
ap = argparse.ArgumentParser()
ap.add_argument("--domains", type=int, default=len(NAMES), help="how many of words.names() to learn")
ap.add_argument("--n", type=int, default=64000)
ap.add_argument("--k", type=int, default=320, help="most codes per cell")
ap.add_argument("--tol", type=float, default=.003, help="stop adding codes once this share of pixels is wrong")
ap.add_argument("--g", type=int, default=128)
ap.add_argument("--m", type=int, nargs=4, default=[24, 32, 12, 32], help="classes: plan 1, plan 2, cell B, cell A")
ap.add_argument("--rows", type=int, default=768)
ap.add_argument("--iters", type=int, default=5000)
ap.add_argument("--sharp", type=float, default=2.0, help=">1 favours likelier choices for the animal: fewer glitches, less variety")
ap.add_argument("--draws", type=int, default=64, help="sampling levels per cell (divides 128)")
ap.add_argument("--dense", dest="compact", action="store_false", help="keep a table entry for unseen contexts too")
ap.add_argument("--out", default="out/model.npz")
a = ap.parse_args()
MS, D, G = a.m, a.domains, a.g
SITES = D * CELLS
t0 = time.time()


def patches(img):                                    # n,T,H,W -> n,CELLS,T*P*P
    return img.view(len(img), T, GH, P, GW, P).permute(0, 2, 4, 1, 3, 5).reshape(len(img), CELLS, -1)


def load(n, d, seed):
    return torch.cat([patches(clips(1000, d, seed + 1_000_000 * d + i)) for i in range(0, n, 1000)])


def onehot(x):
    return F.one_hot(x.long(), C).flatten(1).half()


def kmodes(x):
    x, w = torch.unique(x[:20000], dim=0, return_counts=True)
    if len(x) <= a.k:
        return x
    ox, w = onehot(x), w.float()
    pick = [int(w.argmax())]                          # farthest-point style seeding
    dist = (T * P * P - ox @ ox[pick[0]]).float()
    for q in range(a.k - 1):
        if q % 16 == 15 and (dist * w).sum() / w.sum() < a.tol * T * P * P:
            break
        i = torch.multinomial(dist * w + 1e-6, 1)[0]
        pick.append(i)
        dist = torch.minimum(dist, (T * P * P - ox @ ox[i]).float())
    cen = x[torch.tensor([int(i) for i in pick], device=dev)]
    for _ in range(10):
        z = (ox @ onehot(cen).T).argmax(1)
        s = torch.zeros(len(cen), ox.shape[1], device=dev).index_add_(0, z, ox.float() * w[:, None])
        used = torch.bincount(z, minlength=len(cen)) > 0
        cen = torch.where(used[:, None], s.view(len(cen), -1, C).argmax(-1).to(torch.uint8), cen)
    return torch.unique(cen, dim=0)


def encode(x, book):
    ob = onehot(book).T
    return torch.cat([(onehot(q) @ ob).argmax(1) for q in x.split(8000)])


torch.manual_seed(0)
books, tr, va, err = [], [], [], []
for d in range(D):
    x, v = load(a.n, d, 1), load(2000, d, 900_001)
    for c in range(CELLS):
        b = kmodes(x[:, c])
        books.append(b)
        tr.append(encode(x[:, c], b)); va.append(encode(v[:, c], b))
        err.append((b[va[-1]] != v[:, c]).float().mean())
    del x, v
ks = torch.tensor([len(b) for b in books], device=dev)
base = torch.cat([torch.zeros(1, device=dev, dtype=torch.long), ks.cumsum(0)[:-1]])
NC = int(ks.sum())
tr = torch.stack(tr, 1).view(-1, D, CELLS)            # clip, domain, cell
va = torch.stack(va, 1).view(-1, D, CELLS)
print(f"codec: {NC} codes, val pixel error by domain "
      f"{[round(float(e) * 100, 2) for e in torch.stack(err).view(D, CELLS).mean(1)]}%  [{time.time() - t0:.0f}s]", flush=True)

# reveal order: distance from the body cell; neighbours are never revealed together
r, c = np.arange(CELLS) // GW, np.arange(CELLS) % GW
when = abs(c - 4) + abs(r - 3)


def mutual(x, y):
    j = torch.bincount(x * a.k + y, minlength=a.k ** 2).view(a.k, a.k).float() / len(x)
    return float((j * (j / (j.sum(1, keepdim=True) * j.sum(0, keepdim=True) + 1e-12) + 1e-12).log()).sum())


live = (ks.view(D, CELLS) > 1).any(0).cpu().numpy()
ctx = np.full((SITES, 2), -1)                         # cells read by slots B and A, the same for every domain
for i in np.where(live)[0]:
    cand = [j for j in range(CELLS) if when[j] < when[i] and abs(r[j] - r[i]) <= 2 and abs(j - i) <= 24 and live[j]]
    mi = {j: sum(mutual(tr[:, m, j], tr[:, m, i]) for m in range(D)) for j in cand}
    near = [j for j in cand if abs(r[j] - r[i]) + abs(c[j] - c[i]) == 1]
    rank = sorted(near, key=lambda j: -mi[j]) + sorted((j for j in cand if j not in near), key=lambda j: -mi[j])
    for slot, j in zip((1, 0), rank):
        ctx[i::CELLS, slot] = j
ctx_t = torch.tensor(ctx, device=dev)
sid = torch.arange(SITES, device=dev)
dom = sid // CELLS


def mixture(x, v, restarts=3):
    """Hard-EM mixture of independent categoricals. Returns cluster ids for train and held-out rows."""
    best = None
    cells = torch.arange(x.shape[1], device=dev)
    for _ in range(restarts):
        pick = [int(torch.randint(len(x), (1,)))]
        far = (x != x[pick[0]]).float().mean(1)
        for _ in range(G - 1):
            pick.append(int(torch.multinomial(far ** 2 + 1e-6, 1)))
            far = torch.minimum(far, (x != x[pick[-1]]).float().mean(1))
        z = torch.stack([(x == x[p]).float().mean(1) for p in pick], 1).argmax(1)
        for it in range(40):
            cnt = torch.zeros(G * x.shape[1] * a.k, device=dev).index_add_(
                0, ((z[:, None] * x.shape[1] + cells) * a.k + x).flatten(), torch.ones(x.numel(), device=dev)).view(G, -1, a.k)
            bg = cnt.sum(0, keepdim=True); bg = (bg + .01) / (bg + .01).sum(-1, keepdim=True)
            lp = ((cnt + 2 * bg) / (cnt.sum(-1, keepdim=True) + 2)).log()
            pi = ((torch.bincount(z, minlength=G) + 1.) / (len(z) + G)).log()
            score = lambda q: sum(lp[:, i][:, q[:, i]].T for i in range(q.shape[1])) + pi
            sc, new = score(x).max(1)
            if (new == z).all():
                break
            z = new
        if best is None or sc.mean() > best[0]:
            best = (sc.mean(), z, score(v).argmax(1))
    return best[1], best[2]


# plan regions: cells that say something about the animal (not the clouds in the top row)
region = [[i for i in np.where(live)[0] if r[i] > 0 and (c[i] >= 5) == front] for front in (True, False)]
plans = [[mixture(tr[:, m][:, q], va[:, m][:, q]) for m in range(D)] for q in region]
gtr = torch.stack([torch.stack([p[0] for p in q], 1) for q in plans], -1)     # clip, domain, token
gva = torch.stack([torch.stack([p[1] for p in q], 1) for q in plans], -1)
h1 = torch.stack([torch.bincount(gtr[:, m, 0], minlength=G).float() for m in range(D)])
h2 = torch.stack([torch.bincount(gtr[:, m, 0] * G + gtr[:, m, 1], minlength=G * G).view(G, G).float() for m in range(D)])
p1 = h1 / h1.sum(1, keepdim=True)
back = h2.sum(1, keepdim=True) / h2.sum((1, 2), keepdim=True)
p2 = (h2 + 2 * back) / (h2 + 2 * back).sum(-1, keepdim=True)
dd = torch.arange(D, device=dev)
prior = -((p1 + 1e-6)[dd, gva[..., 0]].log() + (p2 + 1e-6)[dd, gva[..., 0], gva[..., 1]].log()).mean(0)
print(f"plan: {[round(float(q), 2) for q in prior]} nats/clip [{time.time() - t0:.0f}s]", flush=True)
gum = lambda lo, tau: F.one_hot(lo.argmax(-1), lo.shape[-1]).float() if tau is None else F.gumbel_softmax(lo, tau=tau, hard=True)


class Net(torch.nn.Module):
    def __init__(self, hid=128):
        super().__init__()
        Pm = torch.nn.Parameter
        self.cls = torch.nn.ParameterList([Pm(torch.randn(SITES, a.k, m)) for m in MS[2:]])
        self.pc = torch.nn.ParameterList([Pm(torch.randn(SITES, G, m)) for m in MS[:2]])   # plan token -> class
        self.w1, self.b1 = Pm(torch.randn(SITES, sum(MS), hid) * .3), Pm(torch.zeros(SITES, hid))
        self.w2, self.b2 = Pm(torch.randn(SITES, hid, a.k) * .05), Pm(torch.zeros(SITES, a.k))
        self.register_buffer("dead", torch.arange(a.k, device=dev)[None] >= ks[:, None])

    def loss(self, z, g, tau):
        n = len(z)
        f = [gum(self.pc[d], tau)[sid[None], g[:, dom, d]] for d in (0, 1)]
        flat = z.reshape(n, SITES)
        for d in (0, 1):
            j = ctx_t[:, d]
            f.append(gum(self.cls[d], tau)[sid[None], flat[:, dom * CELLS + j.clamp(min=0)]] * (j >= 0)[None, :, None])
        h = F.gelu(torch.einsum("bsi,sih->bsh", torch.cat(f, -1), self.w1) + self.b1)
        lo = (torch.einsum("bsh,shk->bsk", h, self.w2) + self.b2).masked_fill(self.dead, -1e4)
        return F.cross_entropy(lo.flatten(0, 1), flat.flatten(), reduction="none").view(n, D, CELLS).sum(-1)


net = Net().to(dev)
gen = torch.Generator(device=dev).manual_seed(5)


opt = torch.optim.AdamW(net.parameters(), 8e-3, weight_decay=1e-3)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, 8e-3, a.iters)
for it in range(a.iters):
    i = torch.randint(0, len(tr), (384,), device=dev, generator=gen)
    loss = net.loss(tr[i], gtr[i], max(.4, 1.5 * (1 - it / (a.iters * .7)))).mean()
    opt.zero_grad(); loss.backward()
    torch.nn.utils.clip_grad_norm_(net.parameters(), 50.); opt.step(); sched.step()
    if (it + 1) % (a.iters // 3) == 0:
        with torch.no_grad():
            ce, ct = [torch.cat([net.loss(q, h, None) for q, h in zip(x[:2000].split(500), y[:2000].split(500))]).mean(0) + prior
                      for x, y in ((va, gva), (tr, gtr))]
        print(f"  it {it + 1} nats/clip val {[round(float(q), 1) for q in ce]} train {[round(float(q), 1) for q in ct]} [{time.time() - t0:.0f}s]", flush=True)


def quantise(p, U=U):                                      # largest-remainder rounding to U draws
    q = p * U
    fl = q.floor()
    need = (U - fl.sum(1)).round().long()
    rk = (q - fl).argsort(1, descending=True).argsort(1)
    cnt = (fl + (rk < need[:, None])).long().cpu()
    return torch.stack([torch.repeat_interleave(torch.arange(p.shape[1]), row) for row in cnt]).numpy()


with torch.no_grad():
    gs = [gtr[..., 0], gtr[..., 1]]
    draw1 = [quantise(p1[d][None])[0] for d in range(D)]
    draw2 = [quantise((h2[d] + 1e-6) / (h2[d] + 1e-6).sum(1, keepdim=True)) for d in range(D)]   # only pairs seen in training
    # ---- enumerate every possible cell input and quantise ----
    cl = [x.argmax(-1) for x in net.cls]
    pc = [q.argmax(-1) for q in net.pc]
    NP, NC2 = MS[0] * MS[1], MS[2] * MS[3]
    pairs = torch.cartesian_prod(*[torch.arange(m, device=dev) for m in MS[:2]])
    rest = torch.cartesian_prod(*[torch.arange(m, device=dev) for m in MS[2:]])
    xp = torch.cat([F.one_hot(pairs[:, d], MS[d]) for d in (0, 1)], -1).float()
    flat = tr.reshape(-1, SITES)
    rowmap = np.zeros((SITES, NP * NC2), np.int32)
    fallback = np.zeros((SITES, NP * MS[2]), np.int32)
    draws, kls, nrows, seen = [], [], 0, []
    for s in range(SITES):
        d0 = s // CELLS
        k = int(ks[s])
        if k == 1:
            draws.append(np.zeros((1, U), np.int64)); rowmap[s] = fallback[s] = nrows; nrows += 1
            continue
        have = [j >= 0 for j in ctx[s]]
        xr = torch.cat([F.one_hot(rest[:, d], MS[2 + d]).float() * have[d] for d in (0, 1)], -1)
        h = (xp @ net.w1[s][:xp.shape[1]])[:, None] + (xr @ net.w1[s][xp.shape[1]:])[None] + net.b1[s]
        p = (((a.sharp if r[s % CELLS] else 1.) * (F.gelu(h) @ net.w2[s][:, :k] + net.b2[s][:k]))).softmax(-1)   # pair, rest, k
        key = pc[0][s][gs[0][:, d0]] * MS[1] + pc[1][s][gs[1][:, d0]]
        for d in (0, 1):
            key = key * MS[2 + d] + (cl[d][s][flat[:, d0 * CELLS + ctx[s, d]]] if have[d] else 0)
        n = torch.bincount(key, minlength=NP * NC2).float()
        w = n + 1e-4
        p = p.flatten(0, 1)
        used = (n > 0).nonzero()[:, 0]
        seen.append(len(used))
        R = min(a.rows, len(used)) 
        cen = p[w.topk(R).indices]
        for _ in range(12):                          # KL k-means over distributions
            zz = (p @ (cen + 1e-6).log().T).argmax(1)
            num = torch.zeros_like(cen).index_add_(0, zz, p * w[:, None])
            den = torch.zeros(R, device=dev).index_add_(0, zz, w)
            cen = torch.where(den[:, None] > 0, num / den[:, None].clamp(min=1e-9), cen)
        best, zz = (p @ (cen + 1e-6).log().T).max(1)
        kls.append((((p * (p + 1e-9).log()).sum(1) - best) * w).sum() / w.sum())
        rows, back = np.unique(np.repeat(quantise(cen, a.draws), U // a.draws, 1), axis=0, return_inverse=True)   # local codes
        draws.append(rows)
        rowmap[s] = nrows + back.ravel()[zz.cpu().numpy()]
        # contexts never met in training use the commonest table that shares (plan, cell B), then (plan)
        q = n.view(NP * MS[2], MS[3])
        q = torch.where(q.sum(1, keepdim=True) > 0, q, n.view(NP, MS[2], MS[3]).sum(1).repeat_interleave(MS[2], 0))
        q = torch.where(q.sum(1, keepdim=True) > 0, q, n.view(-1, MS[3]).sum(0, keepdim=True))
        fallback[s] = rowmap[s].reshape(-1, MS[3])[np.arange(len(q)), q.argmax(1).cpu().numpy()]
        if a.compact:
            mask = (n == 0).cpu().numpy()
            rowmap[s][mask] = np.repeat(fallback[s], MS[3])[mask]
        nrows += len(rows)
    print(f"tables: {nrows} distributions (at most {max(map(len, draws))} per cell), {sum(seen)} used contexts, row-merge KL {torch.stack(kls).sum() / D:.3f} nats/clip")

pad = lambda t, k: F.pad(t, (0, k - t.shape[1])).cpu().numpy()
np.savez_compressed(a.out, book=torch.cat(books).view(NC, T, P, P).cpu().numpy(), base=base.cpu().numpy(), ks=ks.cpu().numpy(),
                    cg=np.stack([np.pad(q.cpu().numpy(), 0) for q in pc], 1), fallback=fallback, cc=np.stack([q.cpu().numpy() for q in cl], 1),
                    rowmap=rowmap, rowbase=np.cumsum([0] + [len(q) for q in draws]), draws=np.concatenate(draws).astype(np.int16),
                    draw1=np.stack(draw1), draw2=np.stack(draw2), MS=np.array(MS), ctx=ctx, when=when,
                    train_codes=tr.cpu().numpy().astype(np.int16), val_codes=va.cpu().numpy().astype(np.int16))
print(f"saved [{time.time() - t0:.0f}s]")

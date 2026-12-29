"""Procedural training clips: a cat and a dog, each walking, jumping or sitting, 8 looping frames, 64x48.

Every clip has its own random proportions, coat, tail and sky, so a model has a
distribution to learn rather than a fixed set of sprites.
"""
import math
import os
import numpy as np
import torch
import words

W, H, T = 64, 48, 8
SKY, GROUND, DARK, FUR, SHADE, CREAM, CLOUD, BROWN, UMBER, RED = range(10)
PALETTE = [(142, 202, 230), (116, 178, 92), (43, 35, 48), (240, 146, 60),
           (196, 98, 38), (255, 232, 200), (250, 252, 255),
           (150, 104, 74), (94, 62, 48), (214, 56, 62)]
GROUND_Y = 41
DRAWN = ["cat walk", "cat jump", "cat sit", "dog walk", "dog jump", "dog sit"]    # what clips() can draw itself
NAMES = words.names()                                 # subjects x motions


def own_clips(n, domain, seed, device):
    """Clips from clips/<subject motion>.npy (uint8 palette indices, N x 8 x 48 x 64), if you supply one.
    The last tenth is kept back for testing."""
    path = f"clips/{NAMES[domain]}.npy"
    if not os.path.exists(path):
        return None
    x = np.load(path, mmap_mode="r")
    assert x.shape[1:] == (T, H, W) and x.dtype == np.uint8, f"{path}: expected uint8 N x {T} x {H} x {W}, got {x.dtype} {x.shape}"
    cut = len(x) * 9 // 10
    held = seed % 1_000_000 >= 900_000 or seed >= 40_000_000 + 30_000_000
    lo, hi = (cut, len(x)) if held else (0, cut)
    pick = np.sort(np.random.default_rng(seed).integers(lo, hi, n))
    return torch.tensor(np.asarray(x[pick]), device=device)


def clips(n, domain, seed, device="cuda"):
    """uint8 colour indices, shape (n, T, H, W). domain indexes NAMES."""
    own = own_clips(n, domain, seed, device)
    if own is not None:
        return own
    assert NAMES[domain] in DRAWN, f"no drawing code or clips/{NAMES[domain]}.npy for '{NAMES[domain]}'"
    dog, motion = divmod(DRAWN.index(NAMES[domain]), 3)
    fur, shade = (BROWN, UMBER) if dog else (FUR, SHADE)
    g = torch.Generator(device=device).manual_seed(seed)
    ri = lambda lo, hi: torch.randint(lo, hi + 1, (n, 1, 1, 1), generator=g, device=device).float()
    ys = torch.arange(H, device=device).float().view(1, 1, H, 1)
    xs = torch.arange(W, device=device).float().view(1, 1, 1, W)
    ph = torch.arange(T, device=device).float().view(1, T, 1, 1) * 2 * math.pi / T

    blen, bh, leg = ri(18, 25), ri(8, 11), ri(5, 8)
    head, ear, tail = ri(10, 13), ri(3, 5), ri(7, 13)
    coat, curl = ri(0, 2), ri(0, 1)            # plain / striped / cream belly

    if motion != 1:
        lift = torch.zeros_like(ph)
        squash = torch.zeros_like(ph)
        bob = (torch.cos(2 * ph) > 0.5).float()
        swing = 3.2 * torch.sin(ph)
        if motion == 2:                        # breathing instead of bobbing
            bob = (torch.cos(ph) > .3).float()
    else:
        amp = ri(7, 11)
        shape = torch.tensor([0, 0, .55, .9, 1., .9, .55, 0], device=device).view(1, T, 1, 1)
        squash = torch.tensor([1, 3, 0, 0, 0, 0, 0, 2.], device=device).view(1, T, 1, 1)
        lift = (amp * shape).round()
        bob = torch.zeros_like(ph)
        swing = 3. * shape

    img = torch.full((n, T, H, W), SKY, dtype=torch.uint8, device=device)

    def put(mask, colour):
        img.masked_fill_(mask.expand(n, T, H, W), colour)

    box = lambda x0, x1, y0, y1: (xs >= x0) & (xs < x1) & (ys >= y0) & (ys < y1)

    # sky: up to three small clouds in independent slots
    for slot in range(3):
        on, cx, cy = ri(0, 1) > 0, 6 + slot * 21 + ri(0, 9), ri(3, 6)
        put(on & (box(cx, cx + 9, cy, cy + 3) | box(cx + 2, cx + 6, cy - 2, cy)), CLOUD)

    # ground scrolls while walking, still while jumping
    put(ys >= GROUND_Y, GROUND)
    scroll = torch.arange(T, device=device).float().view(1, T, 1, 1) * (2 if motion == 0 else 0)
    put((ys >= GROUND_Y + 3) & (ys < GROUND_Y + 4) & (torch.remainder(xs + scroll, 16) < 5), DARK)

    # body frame
    x0 = 18.
    x1 = x0 + blen
    foot = GROUND_Y - lift
    by1 = foot - leg + squash + bob * 0
    by0 = by1 - bh + bob
    if motion == 2:                            # seated: chest upright, rump on the ground
        x1 = x0 + (blen * .6).round() + 4
        by0 = GROUND_Y - bh - leg - 2 + bob
        by1 = torch.full_like(by0, GROUND_Y)
    # shadow
    put((ys == GROUND_Y) & (xs >= x0 + lift / 2) & (xs < x1 - lift / 2), DARK)

    if motion == 2:                            # tail lies on the ground and flicks
        dots = 10 if dog else 14
        for k in range(dots):
            u = k / (dots - 1.)
            tx = (x0 + 4 - u * (tail - 1)).round()
            ty = (GROUND_Y - 3 - u * u * (3 + curl * 2) * (1 + torch.sin((2 if dog else 1) * ph))).round()
            put(box(tx, tx + 2, ty, ty + 2), (CREAM if dog else shade) if k > dots - 4 else fur)
    elif dog:                                  # short upright tail that wags twice per loop
        sway = 2.2 * torch.sin(2 * ph + .8)
        for k in range(9):
            u = k / 8.
            tx = (x0 - u * 3 + sway * u).round()
            ty = (by0 + 1 - u * (tail - 3)).round()
            put(box(tx, tx + 2, ty, ty + 2), CREAM if k > 6 else fur)
    else:                                      # tail: a curve of dots from the rump
        sway = 1.5 * torch.sin(ph + 1.) if motion == 0 else -3. * swing / 3. + 1
        for k in range(14):
            u = k / 13.
            tx = (x0 + 1 - u * 7 + curl * 5 * u * u + sway * u).round()
            ty = (by0 + 2 - u * tail).round()
            put(box(tx, tx + 2, ty, ty + 2), shade if k > 10 else fur)

    # legs: far pair (shade) then near pair
    for far in (1, 0) if motion != 2 else ():
        for back in (0, 1):
            sgn = 1. if (far ^ back) else -1.
            base = x0 + 1 + far * 3 if back else x1 - 4 - far * 3
            if motion == 0:
                dx = sgn * swing
                up = (torch.cos(ph) * sgn > .5).float() * 2
            else:
                dx = swing * (-1. if back else 1.)
                up = torch.zeros_like(ph)
            L = (foot - by1).clamp(min=1)
            u = ((ys - by1) / L).clamp(0, 1)
            lx = (base + dx * u).round()
            put((ys >= by1 - 1) & (ys < foot - up) & (xs >= lx) & (xs < lx + 3), shade if far else fur)

    if motion == 2:
        slope = ((ys - by0) / (by1 - by0)).clamp(0, 1)
        left = (x1 - 8 - (x1 - 10 - x0) * slope ** .8).round()
        body = (ys >= by0) & (ys < by1) & (xs >= left) & (xs < x1)
        put(body, fur)
        if dog:
            put(body & (coat == 1) & (ys >= by0 + 6) & (ys < by0 + 13) & (xs < x1 - 6), shade)
        else:
            put(body & (coat == 1) & (torch.remainder(ys - by0, 5) >= 3) & (xs < x1 - 6), shade)
        put(body & (coat == 2) & (xs >= x1 - 4) & (ys < by1 - 5), CREAM)
        put(box(x1 - 5, x1 - 4, GROUND_Y - leg - 1, GROUND_Y), shade)                    # front leg
        put(box(x0 + 8, x0 + 11, GROUND_Y - 2, GROUND_Y), shade)                          # hind paw
    else:
        # body with clipped corners
        corner = ((xs < x0 + 1) | (xs >= x1 - 1)) & ((ys < by0 + 1) | (ys >= by1 - 1))
        body = box(x0, x1, by0, by1) & ~corner
        put(body, fur)
        if dog:                                    # plain / saddle patch / cream belly
            put(body & (coat == 1) & (xs >= x0 + 5) & (xs < x0 + 13) & (ys < by0 + 5), shade)
        else:                                      # plain / striped / cream belly
            put(body & (coat == 1) & (torch.remainder(xs - x0, 5) >= 3) & (ys < by0 + bh * .6), shade)
        put(body & (coat == 2) & (ys >= by1 - 3), CREAM)

    # head
    hx0 = x1 - 4
    hx1 = hx0 + head
    hy1 = by0 + 5
    hy0 = hy1 - 9
    hc = ((xs < hx0 + 1) | (xs >= hx1 - 1)) & ((ys < hy0 + 1) | (ys >= hy1 - 1))
    if dog:
        put(box(hx0, hx1 - 2, hy0, hy1) & ~hc, fur)
        put(box(hx1 - 4, hx1 + 2, hy1 - 5, hy1 - 1), CREAM)                  # long muzzle
        put(box(hx1 + 1, hx1 + 3, hy1 - 6, hy1 - 4), DARK)                   # nose
        put(box(hx1 - 6, hx1 - 4, hy0 + 2, hy0 + 4), DARK)                   # eye
        flap = (lift > 5).float() * 2                                        # ears fly up in the air
        put(box(hx0, hx0 + 3, hy0 - flap, hy0 + ear + 3 - flap), shade)      # floppy ear
        put(box(hx0 + 1, hx0 + 6, hy1 - 1, hy1), RED)                        # collar
    else:
        for ex in (hx0, hx1 - 4):
            put((ys >= hy0 - ear) & (ys < hy0 + 1) & (xs >= ex + (hy0 - ys) * .4) & (xs < ex + 4 - (hy0 - ys) * .4), shade)
        put(box(hx0, hx1, hy0, hy1) & ~hc, fur)
        put(box(hx1 - 5, hx1, hy1 - 4, hy1) & ~hc, CREAM)
        put(box(hx1 - 1, hx1, hy1 - 4, hy1 - 3), DARK)
        put(box(hx1 - 5, hx1 - 3, hy0 + 2, hy0 + 5), DARK)
    if motion == 2:                            # one blink per loop
        ex, ey = (hx1 - 6, hy0 + 2) if dog else (hx1 - 5, hy0 + 2)
        shut = torch.arange(T, device=device).view(1, T, 1, 1) == 5
        put(shut & box(ex, ex + 2, ey, ey + 3), fur)
        put(shut & box(ex, ex + 2, ey + 1, ey + 2), shade)
    return img


def to_rgb(img):
    return torch.tensor(PALETTE, dtype=torch.uint8, device=img.device)[img.long()]


def sheet(img, path, cols=8, scale=3):
    """Save clips as rows of frames (first `cols` frames per row)."""
    from PIL import Image
    a = to_rgb(img).cpu()
    n, t = a.shape[:2]
    a = a.permute(0, 2, 1, 3, 4).reshape(n * H, t * W, 3).numpy()
    Image.fromarray(a).resize((t * W * scale, n * H * scale), 0).save(path)


if __name__ == "__main__":
    sheet(torch.cat([clips(2, d, d) for d in range(2, 6)]), "out/data.png", scale=2)

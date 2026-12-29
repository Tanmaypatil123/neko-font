# Neko Mix: new animals mixed from learned ones, inside a font

Open `neko-mix.html` (player) or `neko-mix-nojs.html` (24 clips, no script). Font: `../fonts/NekoMix.ttf`.

69 animals learned from AI video (see `../real`; one was dropped for floating legs) are split into front and back, or head and body, and joined into 113
more. A mix is kept only if its join is no more visible than 95% of the tile edges inside the real clips, there are
no holes or loose pieces and the legs reach the ground (`shape.py`). The font picks a
front, then a back that fits it, then a place and clouds. It cannot make a pair that was not approved.

    python mix.py 95          # find mixes; look at out/mixes.png (lower number = stricter)
    python scenes.py          # training clips
    python train.py --iters 2500
    python fewer_draws.py     # run once after each training; keeps the font under its rule limit
    python compile.py
    python glitch.py          # every output must be an approved animal
    python verify.py 30 5     # font against model
    python page.py

`mix.py` and `train.py` need PyTorch and an NVIDIA GPU. RIGHT and FRONTAL in `mix.py` list which way animals face, by eye.

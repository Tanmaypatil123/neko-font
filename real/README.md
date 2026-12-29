# Neko Real: clips learned from AI video, inside a font

Open `neko-real.html` (player) or `neko-real-nojs.html` (24 clips, no script). Font: `../fonts/NekoReal.ttf`.

70 animals were learned from clips made by FastWan 2.1 1.3B (Apache 2.0). The font picks one of them, its position and
the clouds. It does not invent new animals. Night and snow are palette swaps.

## Rebuild

From the folder above:

    modal run video/make_clips.py::prepare
    modal run video/make_clips.py::generate --run more:far:832:160 --budget 750    # spends Modal credit
    modal volume get neko-video-test clips2 video/
    python video/shrink.py video/clips2 video/good2          # cut out, filter, shrink; look at video/good2.png

Then in this folder, list bad clips in `skip.txt` and run:

    python prep.py 19000 ../video/good2.npz ../video/good1.npz
    python train.py
    python compile.py
    python verify.py 24 5
    python page.py

Limits: 65,535 glyphs and 65,535 colour layers. If either is exceeded, lower the 19000 in `prep.py`.

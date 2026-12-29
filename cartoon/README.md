# Neko Motion: a small video model inside a font

Type `black cat jump night` in this font and the font itself draws an 8-frame looping clip.
No JavaScript, server or GPU is needed to play it.

- `neko-motion.html`: player
- `neko-motion-nojs.html`: 24 clips with no script
- `../fonts/NekoMotion.ttf`: the font

## Train your own

Needs an NVIDIA GPU (about 8 GB) and Python 3.10+.

    pip install torch numpy pillow fonttools uharfbuzz brotli
    python make.py --quick     # rough trial
    python make.py             # full quality

### Change the words

Edit `words.py`.

- **Colours and scenes** are palette swaps. Add a line, then run only `python compile.py` and `python page.py`.
- **Subjects and motions** are learned, so each subject + motion pair needs training clips. Either
  - save your own as `clips/<subject> <motion>.npy`, for example `clips/fox run.npy`: a `uint8` array of shape
    `N x 8 x 48 x 64` holding colour numbers from `PALETTE` in `data.py`. Aim for 10,000+ varied clips; or
  - add drawing code to `clips()` in `data.py`, and the pair's name to `DRAWN`.

Things to know:

- All 8 frames must loop, and each clip should keep the subject in roughly the same place.
- Colours 0, 1 and 6 (sky, ground, cloud) count as background. Ground starts at row 41.
- Every subject must have every motion.
- If the compiler reports too many glyphs, lower `--k`; if too many rules, lower the last number of `--m`.

## How it works

1. **Codec.** Each 8x8-pixel cell has a learned codebook of 8-frame patches, so one code holds look and motion.
2. **Plan.** Two tokens per clip, sampled first, keep the front and back of the animal consistent.
3. **Denoiser.** Masked diffusion with a fixed reveal order: 8 steps fill the 8x6 grid outward from the body.
   Because the order is fixed, this is close to an autoregressive model.
4. **Compiler.** Every possible input is worked out ahead of time and written as font substitution rules.

`verify.py` checks font against model pixel by pixel; `score.py` measures glitches and variety.

The idea of running a diffusion model in a font comes from Max Bridgland's Neuron.ttf. No code from it is used here.

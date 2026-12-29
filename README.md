# Neko Font

A small video model inside a font. Type `brown dog walk` and the font itself draws an 8-frame looping clip.

![Eight clips drawn by the font](preview.gif)

No AI, server or GPU runs when you view it. Everything happens through ordinary OpenType substitution rules.

## Try it

Download a player and open it in Chrome. The font is inside the page.

| Version | What it makes | Player | No JavaScript | Font |
|---|---|---|---|---|
| **Mix** | 182 animals: 69 learned from AI video, 113 mixed from them | [player](mix/neko-mix.html) | [24 clips](mix/neko-mix-nojs.html) | [woff2](fonts/NekoMix.woff2), 0.8 MB |
| **Real** | 70 animals learned from AI video | [player](real/neko-real.html) | [24 clips](real/neko-real-nojs.html) | [woff2](fonts/NekoReal.woff2), 0.4 MB |
| **Cartoon** | Drawn cats and dogs that also jump | [player](cartoon/neko-motion.html) | [24 clips](cartoon/neko-motion-nojs.html) | [woff2](fonts/NekoMotion.woff2), 2.1 MB |

Mix understands: cat, dog / walk, sit / black, white, orange, brown, grey (cats only) / night, snow.

## Use it on a page

Text is your words, a `|`, then 50 random characters from U+0100 to U+017F. New characters give a new clip.

```html
<style>
@font-face { font-family: Neko; src: url(fonts/NekoMix.woff2) }
.clip { font: 256px/.75 Neko; width: 1em; height: .75em; overflow: hidden; white-space: pre;
        animation: play .8s steps(8, end) infinite }
@keyframes play { from { font-variation-settings: "FRAM" 0, "STEP" 8 } to { font-variation-settings: "FRAM" 8, "STEP" 8 } }
</style>
<div class="clip" id="c" role="img" aria-label="A brown dog walking"></div>
<script>
const noise = [...crypto.getRandomValues(new Uint8Array(50))].map(v => String.fromCharCode(256 + (v & 127))).join('')
document.getElementById('c').textContent = 'brown dog walk|' + noise
</script>
```

Use font sizes that are multiples of 64px so pixels stay sharp. `FRAM` is the frame; `STEP` (0 to 8) shows the picture being filled in.

## How it works

1. **Stickers.** The 64x48 picture is an 8x6 grid. Each square is filled by one code, and each code is an 8-frame animated patch,
   so the animal can't change between frames.
2. **Plan.** Random characters choose a front half, then a back half that fits, and a place.
3. **Filling in.** Masked diffusion in 8 steps with a fixed order, working outward from the body. Because the order is fixed,
   it is close to an autoregressive model.
4. **Compiling.** Every input the small network can meet is worked out ahead of time and written as font rules.

Limits: Mix and Real choose among approved animals and vary the place and clouds; they don't invent new ones. The cartoon version
mixes freely but has visible glitches, mostly when jumping. Night and snow are colour swaps.

## Train your own

Needs Python 3.10+ and an NVIDIA GPU (tested on an RTX 3060 12 GB). Install the CUDA build of PyTorch, then:

    pip install -r requirements.txt
    cd cartoon
    python make.py --quick

- [cartoon](cartoon/README.md): one command, and the easiest place to add your own words
- [real](real/README.md): learns from AI video clips. Written for cats and dogs, so expect to edit code
- [mix](mix/README.md): joins learned animals into new ones

## Credits

- The idea of a diffusion model in a font comes from Max Bridgland's [Neuron.ttf](https://github.com/M4cs/Neuron.ttf). No code from it is used.
- Training clips for Real and Mix were made with [FastWan 2.1 1.3B](https://huggingface.co/FastVideo/FastWan2.1-T2V-1.3B-Diffusers) (Apache 2.0).
- Built with Claude Code.

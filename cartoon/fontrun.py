"""Run the font in HarfBuzz and rebuild the pixels it would paint."""
import os
import numpy as np, uharfbuzz as hb
import words
from data_palette import PALETTE

RGB = np.array(PALETTE, np.uint8)
NAMES = words.names()

def text(d, u, colour=-1, scene=-1):
    w = ([words.COLOURS[colour][0][0]] if colour >= 0 else []) + [NAMES[d]] + ([words.SCENES[scene][0][0]] if scene >= 0 else [])
    return " ".join(w) + "|" + "".join(chr(0x100 + int(n)) for n in [*u[2:26], *u[:2], *u[26:]])   # plan draws sit mid-tape

def style_rgb(colour=-1, scene=-1):
    p = RGB.copy()
    for t, i in ((words.COLOURS, colour), (words.SCENES, scene)):
        if i >= 0:
            for k, v in t[i][1].items(): p[k] = v
    return p

class Font:
    def __init__(self, path=None):
        path = path or os.environ.get("FONT", "out/NekoMotion")
        self.font = hb.Font(hb.Face(hb.Blob.from_file_path(path + ".ttf")))
        z = np.load(path + "-tiles.npz")
        self.tiles, self.first, self.pal = z["tiles"], int(z["first_tile"]), z["palette"]

    def shape(self, s, frame, step=8):
        self.font.set_variations({"FRAM": frame, "STEP": step})
        b = hb.Buffer(); b.add_str(s); b.guess_segment_properties()
        hb.shape(self.font, b)
        return b

    def image(self, s, frame, step=8):
        """Palette indices, painted in order; 254 = nothing drawn."""
        b = self.shape(s, frame, step)
        img = np.full((48, 64), 254, np.uint8)
        pen = 0
        for g, p in zip(b.glyph_infos, b.glyph_positions):
            t = g.codepoint - self.first
            if 0 <= t < len(self.tiles):
                x, y = (pen + p.x_offset) // 16, 48 - p.y_offset // 16
                q = self.tiles[t].reshape(4, 4)
                w = img[y:y + 4, x:x + 4]
                w[q != 255] = q[q != 255]
            pen += p.x_advance
        return img

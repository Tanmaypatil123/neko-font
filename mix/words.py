"""Vocabulary of the real-clip font. Animals, actions and fur colours are learned; scenes are palette swaps."""
import json, os
import numpy as np
SUBJECTS = [("cat", "kitten"), ("dog", "puppy")]
MOTIONS = [("walk",), ("sit",)]
COLOURS = [(("black",), {}), (("white",), {}), (("orange", "golden", "ginger"), {}), (("brown",), {}), (("grey", "gray"), {})]      # picks among learned animals
SKY, GROUND, CLOUD = 0, 1, 2
SCENES = [(("night",), {SKY: (26, 32, 70), GROUND: (40, 78, 76), CLOUD: (88, 96, 142)}),
          (("snow",), {SKY: (196, 214, 230), GROUND: (240, 245, 250), CLOUD: (255, 255, 255)})]
BACKGROUND = (SKY, GROUND, CLOUD)
PALETTE = [(142, 202, 230), (116, 178, 92), (255, 255, 255)]
if os.path.exists(os.path.join(os.path.dirname(__file__), "palette.json")):
    PALETTE += [tuple(c) for c in json.load(open(os.path.join(os.path.dirname(__file__), "palette.json")))]


def names():
    return [f"{s[0]} {m[0]}" for s in SUBJECTS for m in MOTIONS]

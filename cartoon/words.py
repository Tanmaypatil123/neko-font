"""The whole vocabulary. Subjects and motions are learned; colours and scenes are palette swaps."""
SUBJECTS = [("cat", "kitten"), ("dog", "puppy")]
MOTIONS = [("walk",), ("jump",), ("sit",)]
# palette index -> RGB, applied on top of data.PALETTE
SKY, GROUND, DARK, FUR, SHADE, CREAM, CLOUD, BROWN, UMBER, RED = range(10)


def coat(main, shade):
    return {FUR: main, BROWN: main, SHADE: shade, UMBER: shade}


COLOURS = [(("black",), coat((84, 80, 102), (50, 46, 62))), (("white",), coat((246, 242, 236), (204, 196, 192))),
           (("grey", "gray"), coat((150, 156, 168), (104, 110, 124)))]
SCENES = [(("night",), {SKY: (26, 32, 70), GROUND: (40, 78, 76), CLOUD: (88, 96, 142)}),
          (("snow",), {SKY: (196, 214, 230), GROUND: (240, 245, 250), CLOUD: (255, 255, 255)})]
BACKGROUND = (SKY, GROUND, CLOUD)


def names():
    return [f"{s[0]} {m[0]}" for s in SUBJECTS for m in MOTIONS]

import words
def sty(i):
    """Colour and scene shown for demo clip i."""
    return (i * 2 + i // 4) % (len(words.COLOURS) + 1) - 1, (i // 3) % (len(words.SCENES) + 1) - 1

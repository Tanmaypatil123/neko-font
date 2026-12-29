"""Coarser random levels per cell (64 -> 32): fewer font rules, clouds slightly less finely weighted."""
import numpy as np
z = dict(np.load("out/model.npz")); z["draws"] = np.repeat(z["draws"][:, 1::4], 4, 1); np.savez_compressed("out/model.npz", **z)

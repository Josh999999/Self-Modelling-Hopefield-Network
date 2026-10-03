"""This file contains all Global / Environmental variables"""
import numpy as np

DEFAULT_SEED = 42
UPDATE_WITH_REPLACEMENT = True
STATIC_UPDATES = True
N = 100


RNG = np.random.default_rng(DEFAULT_SEED)

def reseed(seed: int = DEFAULT_SEED) -> np.random.Generator:
    global RNG
    RNG = np.random.default_rng(seed)


FIGURE_FOLDER = ""
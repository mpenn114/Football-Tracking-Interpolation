"""Run the verbatim Neat_Code_{1H,2H}.ipynb cells (commit 812af04) as top-level code."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from Helper_Functions import Load_Test_Data
from scipy.ndimage import gaussian_filter
from scipy.optimize import linear_sum_assignment

CELLS = Path(__file__).parent / "cells"
# load, parameters, filter, tracking, smoothing, weight sweep, in-phase, out-of-phase
ORDER = {
    "1H": (3, 7, 9, 11, 13, 15, 17, 19),
    "2H": (2, 6, 8, 10, 13, 15, 17, 19),
}


def run_cell(namespace, half, index):
    path = CELLS / f"{half}_{index:02d}.py"
    exec(compile(path.read_text(), str(path), "exec"), namespace)


def run(half, results_x, results_y):
    """Execute one half in the current directory and return the cell namespace.

    The cwd must hold the two Sample_Game_1 CSVs; the .npy outputs are written there.
    """
    namespace = {
        "np": np,
        "plt": plt,
        "Load_Test_Data": Load_Test_Data,
        "gaussian_filter": gaussian_filter,
        "linear_sum_assignment": linear_sum_assignment,
        "tqdm": lambda iterable: iterable,
        "results_x": results_x,
        "results_y": results_y,
    }
    for index in ORDER[half]:
        run_cell(namespace, half, index)
    return namespace
